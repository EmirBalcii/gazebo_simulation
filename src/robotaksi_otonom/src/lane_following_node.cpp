// Serit takip dugumu (gercek aractaki algoritma).
//
// Simulasyon uyarlamasinda algoritmaya dokunulmadi. Degisiklikler:
//   * show_gui parametresi: false ise OpenCV pencereleri/trackbar'lar acilmaz
//     (ekransiz calistirma icin). Varsayilan true = gercek aractaki gibi.
//   * /lane/debug_image: sonuc goruntusu (cizgiler + yon cizgisi + ROI) ROS'a da
//     yayinlanir; RViz'de izlenebilir. publish_debug parametresiyle kapatilir.
//   * lane_lines icinde bos eleman (make_points'in egim~0 durumunda dondurdugu {})
//     varsa indeksleme cokmesin diye koruma eklendi; davranis ayni.
// Kamera topic'i kodda hala /zed_left_image_raw; simulasyonda launch dosyasi
// bunu /zed/zed_node/rgb/image_rect_color'a yeniden esler.

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_msgs/msg/string.hpp>
#include <cv_bridge/cv_bridge.h>

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include <cmath>
#include <vector>
#include <memory>
#include <algorithm>

using namespace cv;
using namespace std;

class Serit {
public:
    Mat image;
    // 8 noktaya (16 koordinat) çıkarıldı
    int x1, y1, x2, y2, x3, y3, x4, y4, x5, y5, x6, y6, x7, y7, x8, y8;
    string kesikli = "";

    // Constructor 8 nokta alacak şekilde güncellendi
    Serit(const Mat& img, int rx1, int ry1, int rx2, int ry2,
          int rx3, int ry3, int rx4, int ry4, int rx5, int ry5,
          int rx6, int ry6, int rx7, int ry7, int rx8, int ry8)
        : image(img), x1(rx1), y1(ry1), x2(rx2), y2(ry2),
          x3(rx3), y3(ry3), x4(rx4), y4(ry4),
          x5(rx5), y5(ry5), x6(rx6), y6(ry6),
          x7(rx7), y7(ry7), x8(rx8), y8(ry8) {}

    vector<Point> cropMatris() {
        // Sıralı takip: Sol sınır -> Üst sınır -> Sağ sınır -> Çentik Sağ Taban -> Çentik İçleri -> Çentik Sol Taban
        return {Point(x1,y1), Point(x2,y2), Point(x3,y3), Point(x4,y4),
                Point(x5,y5), Point(x6,y6), Point(x7,y7), Point(x8,y8)};
    }

    Mat cropImage() {
        Mat mask = Mat::zeros(image.size(), CV_8UC1);
        vector<vector<Point>> polys = {cropMatris()};
        fillPoly(mask, polys, 255);
        Mat cropped;
        bitwise_and(image, image, cropped, mask);
        return cropped;
    }

    double FilterThresholdParam(const Mat& crop) {
        Mat gray;
        cvtColor(crop, gray, COLOR_BGR2GRAY);
        Scalar m = cv::mean(gray);
        return m[0];
    }

    Mat FilterThreshold(const Mat& crop, double lowerT, double upperT) {
        Mat gray, thresh;
        cvtColor(crop, gray, COLOR_BGR2GRAY);
        threshold(gray, thresh, lowerT, upperT, THRESH_BINARY);
        Mat kernel = getStructuringElement(MORPH_RECT, Size(5,5));
        dilate(thresh, thresh, kernel);
        erode(thresh, thresh, kernel);
        return thresh;
    }

    Mat FilterCanny(const Mat& thres) {
        Mat blur, canny;
        medianBlur(thres, blur, 5);
        Canny(blur, canny, lowCanny, upCanny);
        return canny;
    }

    vector<Vec4i> houghLines(const Mat& canny) {
        vector<Vec4i> lines;
        HoughLinesP(canny, lines, 1, CV_PI/180.0, 20, minLineLen, maxLineGap);
        return lines;
    }

    vector<vector<int>> average_slope_intercept(const vector<Vec4i>& line_segments) {
        vector<pair<double, double>> left_fit, right_fit;
        double boundary = 7.0 / 12.0;
        int width = image.cols;
        int left_bound  = static_cast<int>(width * boundary);
        int right_bound = static_cast<int>(width * (1.08 - boundary));

        int rightLen = 0, leftLen = 0;

        for (const auto& seg : line_segments) {
            int x1s = seg[0], y1s = seg[1], x2s = seg[2], y2s = seg[3];
            if (x1s == x2s) continue;

            vector<Point2f> pts = {Point2f(x1s,y1s), Point2f(x2s,y2s)};
            Vec4f line;
            fitLine(pts, line, DIST_L2, 0, 0.01, 0.01);
            double vx = line[0], vy = line[1];
            double slope = (vx != 0) ? vy / vx : 1e6;
            double intercept = y1s - slope * x1s;

            int line_len = abs(y2s - y1s);

            if (slope < 0 && x1s < left_bound && x2s < left_bound) {
                left_fit.emplace_back(slope, intercept);
                if (line_len >= 120 && line_len > leftLen) leftLen = line_len;
            } else if (slope > 0 && x1s > right_bound && x2s > right_bound) {
                right_fit.emplace_back(slope, intercept);
                if (line_len >= 120 && line_len > rightLen) rightLen = line_len;
            }
        }

        if (rightLen > leftLen) solKesikli_++;
        else if (leftLen > rightLen) sagKesikli_++;

        if (abs(solKesikli_ - sagKesikli_) > 10)
            kesikli = (solKesikli_ > sagKesikli_) ? "sol" : "sag";

        if (solKesikli_ >= 75 || sagKesikli_ >= 75)
            solKesikli_ = sagKesikli_ = 0;

        // Python'daki gibi: lane_lines'a önce SOL sonra SAĞ ekleniyor.
        // Tek çizgi kaldığında hangi tarafın geldiğini bilmek için
        // ayrıca işaretliyoruz (compute_lane_angle_2 bunu kullanacak).
        last_has_left_  = !left_fit.empty();
        last_has_right_ = !right_fit.empty();

        vector<vector<int>> lane_lines;
        if (!left_fit.empty()) {
            double avg_slope = 0, avg_int = 0;
            for (auto& p : left_fit) { avg_slope += p.first; avg_int += p.second; }
            avg_slope /= left_fit.size(); avg_int /= left_fit.size();
            lane_lines.push_back(make_points(avg_slope, avg_int));
        }
        if (!right_fit.empty()) {
            double avg_slope = 0, avg_int = 0;
            for (auto& p : right_fit) { avg_slope += p.first; avg_int += p.second; }
            avg_slope /= right_fit.size(); avg_int /= right_fit.size();
            lane_lines.push_back(make_points(avg_slope, avg_int));
        }

        return lane_lines;
    }

    vector<int> make_points(double slope, double intercept) {
        int height = image.rows, width = image.cols;
        if (abs(slope) < 1e-6) return {};

        int y1 = height - 100;
        int y2 = static_cast<int>(y1 * 3.0 / 5.0);
        int x1 = static_cast<int>((y1 - intercept) / slope);
        int x2 = static_cast<int>((y2 - intercept) / slope);

        x1 = max(-width, min(2 * width, x1));
        x2 = max(-width, min(2 * width, x2));

        return {x1, y1, x2, y2};
    }

    // Python'daki compute_lane_angle_2 ile birebir aynı tek-şerit mantığı:
    // - Sadece SAĞ çizgi varsa: atan2(y,x) -> derece -> ceil -> (>180 ise 30)
    // - Sadece SOL çizgi varsa: atan2(y,x) -> derece -> +85 -> ceil -> (>180 ise 140)
    // - İkisi de varsa: ortalama x_offset/y_offset ile atan tabanlı klasik hesap
    int compute_lane_angle_2(const vector<vector<int>>& lane_lines, double cam_offset = -0.01) {
        int height = image.rows, width = image.cols;
        int mid = static_cast<int>(width / 2.0 * (1 + cam_offset));
        int steering_angle;

        bool hasLeft  = last_has_left_;
        bool hasRight = last_has_right_;

        // [SIM] make_points bos {} dondurduyse o cizgiyi yok say (indeksleme cokmesin)
        if (hasLeft && (lane_lines.empty() || lane_lines[0].size() < 4)) hasLeft = false;
        if (hasRight) {
            size_t ri = last_has_left_ ? 1 : 0;
            if (lane_lines.size() <= ri || lane_lines[ri].size() < 4) hasRight = false;
        }

        if (!hasLeft && !hasRight) {
            // Python: len(left_lines)==0 and len(right_lines)==0 -> steering_angle = 110
            steering_angle = 110;
        }
        else if (!hasLeft) {
            // Python: len(left_lines)==0 -> sadece sağ çizgi var
            const auto& right_line = lane_lines[last_has_left_ ? 1 : 0];
            double right_mid_x = (right_line[0] + right_line[2]) / 2.0;
            double right_mid_y = (right_line[1] + right_line[3]) / 2.0;

            double mid_point_deltaX = right_mid_x * (1 + cam_offset);
            double mid_point_deltaY = right_mid_y * (1 + cam_offset);

            double lane_angle_radians = atan2(mid_point_deltaY, mid_point_deltaX);
            double angle_deg = lane_angle_radians * 180.0 / CV_PI;
            steering_angle = static_cast<int>(ceil(angle_deg));

            if (steering_angle > 180) steering_angle = 30;
        }
        else if (!hasRight) {
            // Python: len(right_lines)==0 -> sadece sol çizgi var
            const auto& left_line = lane_lines[0];
            double left_mid_x = (left_line[0] + left_line[2]) / 2.0;
            double left_mid_y = (left_line[1] + left_line[3]) / 2.0;

            double mid_point_deltaX = left_mid_x * (1 + cam_offset);
            double mid_point_deltaY = left_mid_y * (1 + cam_offset);

            double lane_angle_radians = atan2(mid_point_deltaY, mid_point_deltaX);
            double angle_deg = lane_angle_radians * 180.0 / CV_PI;
            angle_deg += 85;
            steering_angle = static_cast<int>(ceil(angle_deg));

            if (steering_angle > 180) steering_angle = 140;
        }
        else {
            // İkisi de var: orijinal klasik orta-nokta hesabı
            const auto& left  = lane_lines[0];
            const auto& right = lane_lines[1];
            int lx2 = left[2], rx2 = right[2];
            int x_offset = (lx2 + rx2) / 2 - mid;
            int y_offset = height / 2;
            double rad = atan(static_cast<double>(x_offset) / y_offset);
            steering_angle = static_cast<int>(rad * (180.0 / CV_PI)) + 90;
        }

        // Python: tabelasız manevralı dönüşlerde hata vermemesi için clamp
        if (steering_angle <= 35) steering_angle = 55;
        if (steering_angle >= 130) steering_angle = 115;

        return steering_angle;
    }

    void display_heading_line(int angle, Mat& out) {
        int h = image.rows, w = image.cols;
        if (angle == 180) angle = 178;
        if (angle == 0)   angle = 2;

        double rad = angle * CV_PI / 180.0;
        int x1 = w / 2;
        int y1 = h - 100;
        int x2 = x1 - static_cast<int>((h / 2.0) / tan(rad));
        int y2 = static_cast<int>(y1 * 3.0 / 5.0) + 100;

        line(out, Point(x1, y1), Point(x2, y2), Scalar(255,0,255), 5);
    }

    void drawPolyLines(Mat& out) {
        vector<Point> pts = cropMatris();
        polylines(out, {pts}, true, Scalar(0,255,0), 4);
    }

    static int lowCanny, upCanny, minLineLen, maxLineGap;

private:
    int solKesikli_ = 0, sagKesikli_ = 0;
    bool last_has_left_  = false;
    bool last_has_right_ = false;
};

int Serit::lowCanny   = 85;
int Serit::upCanny    = 180;
int Serit::minLineLen = 7;
int Serit::maxLineGap = 70;

class LaneFollowingNode : public rclcpp::Node {
public:
    LaneFollowingNode() : Node("lane_following_node") {
        show_gui_ = this->declare_parameter<bool>("show_gui", true);
        publish_debug_ = this->declare_parameter<bool>("publish_debug", true);

        // ROI ve esik ayarlari parametre olarak da verilebilir (varsayilanlar gercek aractaki degerler)
        roi_x1 = declare_parameter<int>("roi_x1", roi_x1); roi_y1 = declare_parameter<int>("roi_y1", roi_y1);
        roi_x2 = declare_parameter<int>("roi_x2", roi_x2); roi_y2 = declare_parameter<int>("roi_y2", roi_y2);
        roi_x3 = declare_parameter<int>("roi_x3", roi_x3); roi_y3 = declare_parameter<int>("roi_y3", roi_y3);
        roi_x4 = declare_parameter<int>("roi_x4", roi_x4); roi_y4 = declare_parameter<int>("roi_y4", roi_y4);
        roi_x5 = declare_parameter<int>("roi_x5", roi_x5); roi_y5 = declare_parameter<int>("roi_y5", roi_y5);
        roi_x6 = declare_parameter<int>("roi_x6", roi_x6); roi_y6 = declare_parameter<int>("roi_y6", roi_y6);
        roi_x7 = declare_parameter<int>("roi_x7", roi_x7); roi_y7 = declare_parameter<int>("roi_y7", roi_y7);
        roi_x8 = declare_parameter<int>("roi_x8", roi_x8); roi_y8 = declare_parameter<int>("roi_y8", roi_y8);
        lower_mul_x10 = declare_parameter<int>("lower_mul_x10", lower_mul_x10);
        upper_mul_x10 = declare_parameter<int>("upper_mul_x10", upper_mul_x10);

        pub_angle_ = this->create_publisher<std_msgs::msg::Int32>("/lane/angle", 10);
        pub_kesikli_ = this->create_publisher<std_msgs::msg::String>("/lane/kesikli", 10);
        if (publish_debug_) {
            pub_debug_ = this->create_publisher<sensor_msgs::msg::Image>("/lane/debug_image", 1);
        }

        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/zed_left_image_raw", 10,
            std::bind(&LaneFollowingNode::imageCallback, this, std::placeholders::_1));

        if (show_gui_) {
            cv::namedWindow("Region Of Interest", cv::WINDOW_NORMAL);
            cv::namedWindow("Filter", cv::WINDOW_NORMAL);
            cv::namedWindow("HoughLinesP", cv::WINDOW_NORMAL);
            cv::namedWindow("Result", cv::WINDOW_NORMAL);
            createTrackbars();
        }

        RCLCPP_INFO(this->get_logger(),
            "Lane following node basladi - /zed_left_image_raw dinleniyor (gui=%s)",
            show_gui_ ? "acik" : "kapali");
    }

private:
    rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr pub_angle_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_kesikli_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_debug_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    bool show_gui_{true};
    bool publish_debug_{true};

    // Ana Yamuk Noktaları
    int roi_x1 = 178, roi_y1 = 632;
    int roi_x2 = 486, roi_y2 = 340;
    int roi_x3 = 810, roi_y3 = 346;
    int roi_x4 = 1061, roi_y4 = 625;

    // Dikdörtgen Çentik Noktaları (Başlangıç için makul varsayılan değerler)
    int roi_x5 = 769, roi_y5 = 607; // Çentik Sağ Dış (Taban)
    int roi_x6 = 761, roi_y6 = 510; // Çentik Sağ İç (Yukarıda)
    int roi_x7 = 550, roi_y7 = 510; // Çentik Sol İç (Yukarıda)
    int roi_x8 = 550, roi_y8 = 599; // Çentik Sol Dış (Taban)

    int lower_mul_x10 = 75, upper_mul_x10 = 87;

    std::string last_kesikli_{""};

    void imageCallback(const sensor_msgs::msg::Image::SharedPtr msg) {
        cv_bridge::CvImagePtr cv_ptr;
        try {
            // Gercek ZED SDK bgra8, simulasyon rgb8 yayinlar; cv_bridge ikisini de cevirir.
            cv_ptr = cv_bridge::toCvCopy(msg, "bgra8");
        } catch (cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge hatasi: %s", e.what());
            return;
        }

        Mat bgra_frame = cv_ptr->image;
        if (bgra_frame.empty()) return;

        Mat bgr_frame;
        cvtColor(bgra_frame, bgr_frame, COLOR_BGRA2BGR);

        // 8 Noktanın tümü nesneye geçiriliyor
        Serit serit(bgr_frame,
            roi_x1, roi_y1, roi_x2, roi_y2,
            roi_x3, roi_y3, roi_x4, roi_y4,
            roi_x5, roi_y5, roi_x6, roi_y6,
            roi_x7, roi_y7, roi_x8, roi_y8);

        Mat cropped     = serit.cropImage();
        double mean_val = serit.FilterThresholdParam(cropped);

        double low_t = mean_val * (lower_mul_x10 / 10.0);
        double up_t  = mean_val * (upper_mul_x10 / 10.0);

        Mat thres = serit.FilterThreshold(cropped, low_t, up_t);
        Mat canny = serit.FilterCanny(thres);

        auto hlines     = serit.houghLines(canny);
        auto lane_lines = serit.average_slope_intercept(hlines);

        if (!serit.kesikli.empty() && serit.kesikli != last_kesikli_) {
            RCLCPP_WARN(this->get_logger(), "Kesikli serit: %s", serit.kesikli.c_str());
            last_kesikli_ = serit.kesikli;

            auto kesikli_msg = std_msgs::msg::String();
            kesikli_msg.data = serit.kesikli;
            pub_kesikli_->publish(kesikli_msg);
        }

        int steering = serit.compute_lane_angle_2(lane_lines);

        auto angle_msg = std_msgs::msg::Int32();
        angle_msg.data = steering;
        pub_angle_->publish(angle_msg);

        if (!show_gui_ && !publish_debug_) return;

        Mat result = bgr_frame.clone();
        for (const auto& ln : lane_lines) {
            if (ln.size() >= 4)
                line(result, Point(ln[0], ln[1]), Point(ln[2], ln[3]),
                     Scalar(0,0,255), 10);
        }

        serit.display_heading_line(steering, result);
        serit.drawPolyLines(result);
        putText(result, "aci: " + std::to_string(steering), Point(30, 50),
                FONT_HERSHEY_SIMPLEX, 1.2, Scalar(255, 0, 255), 3);

        if (publish_debug_) {
            pub_debug_->publish(*cv_bridge::CvImage(msg->header, "bgr8", result).toImageMsg());
        }
        if (show_gui_) {
            imshow("Result", result);
            imshow("Canny", canny);
            waitKey(1);
        }
    }

    void createTrackbars() {
        auto nothing = [](int, void*) {};
        cv::createTrackbar("x1", "Region Of Interest", &roi_x1, 2000, nothing);
        cv::createTrackbar("y1", "Region Of Interest", &roi_y1, 2000, nothing);
        cv::createTrackbar("x2", "Region Of Interest", &roi_x2, 2000, nothing);
        cv::createTrackbar("y2", "Region Of Interest", &roi_y2, 2000, nothing);
        cv::createTrackbar("x3", "Region Of Interest", &roi_x3, 2000, nothing);
        cv::createTrackbar("y3", "Region Of Interest", &roi_y3, 2000, nothing);
        cv::createTrackbar("x4", "Region Of Interest", &roi_x4, 2000, nothing);
        cv::createTrackbar("y4", "Region Of Interest", &roi_y4, 2000, nothing);

        // Yeni eklenen 4 noktanın Trackbar'ları (x5-y5, x6-y6, x7-y7, x8-y8)
        cv::createTrackbar("x5", "Region Of Interest", &roi_x5, 2000, nothing);
        cv::createTrackbar("y5", "Region Of Interest", &roi_y5, 2000, nothing);
        cv::createTrackbar("x6", "Region Of Interest", &roi_x6, 2000, nothing);
        cv::createTrackbar("y6", "Region Of Interest", &roi_y6, 2000, nothing);
        cv::createTrackbar("x7", "Region Of Interest", &roi_x7, 2000, nothing);
        cv::createTrackbar("y7", "Region Of Interest", &roi_y7, 2000, nothing);
        cv::createTrackbar("x8", "Region Of Interest", &roi_x8, 2000, nothing);
        cv::createTrackbar("y8", "Region Of Interest", &roi_y8, 2000, nothing);

        cv::createTrackbar("lowerCanny",    "Filter",       &Serit::lowCanny,   255, nothing);
        cv::createTrackbar("upperCanny",    "Filter",       &Serit::upCanny,    255, nothing);
        cv::createTrackbar("minLineLength", "HoughLinesP",  &Serit::minLineLen, 255, nothing);
        cv::createTrackbar("maxLineGap",    "HoughLinesP",  &Serit::maxLineGap, 255, nothing);

        cv::createTrackbar("LowerMul x10", "Filter", &lower_mul_x10, 200, nothing);
        cv::createTrackbar("UpperMul x10", "Filter", &upper_mul_x10, 200, nothing);
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = make_shared<LaneFollowingNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    cv::destroyAllWindows();
    return 0;
}
