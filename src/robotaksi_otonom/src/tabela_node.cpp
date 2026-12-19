// Tabela algilama dugumu (gercek aractaki tabela paketinden, ~/Desktop/28.06/src/tabela).
// Simulasyon uyarlamasi - algilama/YOLO kodu ayni. Degisiklikler:
//   * model_path / classes_path parametreleri; varsayilan bu paketin share/model klasoru
//     (gercek kod 'install/tabela/...' goreli yolunu kullaniyordu, sadece workspace kokunden calisir).
//   * show_gui parametresi: false ise goruntuleme penceresi/thread'i acilmaz.
//   * CUDA saglayicisi eklenemezse CPU ile devam eder.
// Kamera topic'leri kodda ayni (/zed_left_image_raw_2, /zed_depth_raw_2); launch dosyasi
// simulasyondaki ikinci ZED'e yeniden esler.
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <std_msgs/msg/string.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <onnxruntime_cxx_api.h>

#include <fstream>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>

#include <ament_index_cpp/get_package_share_directory.hpp>

class TabelaNode : public rclcpp::Node {
public:
    TabelaNode() : Node("tabela_node"), running_(true) {
        auto qos = rclcpp::QoS(1).best_effort();

        rgb_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/zed_left_image_raw_2", qos,
            std::bind(&TabelaNode::rgb_callback, this, std::placeholders::_1));

        depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/zed_depth_raw_2", qos,
            std::bind(&TabelaNode::depth_callback, this, std::placeholders::_1));

        publisher_ = this->create_publisher<std_msgs::msg::String>("/traffic_sign", 10);

        const std::string share = ament_index_cpp::get_package_share_directory("robotaksi_otonom");
        const std::string classes_path = this->declare_parameter<std::string>(
            "classes_path", share + "/model/classes.txt");
        const std::string model_path = this->declare_parameter<std::string>(
            "model_path", share + "/model/epoch34.onnx");
        show_gui_ = this->declare_parameter<bool>("show_gui", true);

        load_classes(classes_path);
        load_model(model_path);

        if (show_gui_) {
            cv::namedWindow("Tabela Detection", cv::WINDOW_NORMAL);
            cv::resizeWindow("Tabela Detection", 800, 450);
        }

        // Inference (GPU/CUDA, bloklayan) ve display (imshow) artik iki
        // ayri thread'de calisiyor. Boylece session_.Run() icin gecen
        // 30-100ms+ suresi GUI penceresini dondurmuyor / drop yaratmiyor.
        inference_thread_ = std::thread(&TabelaNode::inference_loop, this);
        if (show_gui_)
            display_thread_ = std::thread(&TabelaNode::display_loop, this);

        RCLCPP_INFO(this->get_logger(), "Tabela Node hazır!");
    }

    ~TabelaNode() {
        running_ = false;
        if (inference_thread_.joinable())
            inference_thread_.join();
        if (display_thread_.joinable())
            display_thread_.join();
        if (show_gui_)
            cv::destroyAllWindows();
    }

private:
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgb_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;

    cv::Mat latest_rgb_;
    cv::Mat latest_depth_;
    std::mutex rgb_mutex_;
    std::mutex depth_mutex_;

    // Son inference sonuçları
    std::vector<cv::Rect> last_boxes_;
    std::vector<float> last_confidences_;
    std::vector<int> last_class_ids_;
    std::vector<float> last_distances_;
    std::mutex result_mutex_;

    std::atomic<bool> running_;
    bool show_gui_{true};
    std::thread inference_thread_;
    std::thread display_thread_;

    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "tabela"};
    Ort::Session session_{nullptr};
    Ort::SessionOptions session_options_;
    std::vector<std::string> classes_;

    void load_classes(const std::string& path) {
        std::ifstream ifs(path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            classes_.push_back(line);
        }
        RCLCPP_INFO(this->get_logger(), "%zu sınıf yüklendi.", classes_.size());
    }

    void load_model(const std::string& path) {
        session_options_.SetIntraOpNumThreads(4);
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        bool cuda = true;
        try {
            OrtCUDAProviderOptions cuda_options;
            cuda_options.device_id = 0;
            session_options_.AppendExecutionProvider_CUDA(cuda_options);
            session_ = Ort::Session(env_, path.c_str(), session_options_);
        } catch (const Ort::Exception& e) {
            // [SIM] CUDA yoksa/hata verirse CPU ile devam
            RCLCPP_WARN(this->get_logger(), "CUDA ile acilamadi (%s), CPU kullaniliyor", e.what());
            cuda = false;
            Ort::SessionOptions cpu_options;
            cpu_options.SetIntraOpNumThreads(4);
            cpu_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
            session_ = Ort::Session(env_, path.c_str(), cpu_options);
        }
        RCLCPP_INFO(this->get_logger(), "ONNX modeli yüklendi (%s): %s", cuda ? "CUDA" : "CPU", path.c_str());
    }

    void rgb_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
        try {
            cv::Mat img = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGRA8)->image;
            cv::cvtColor(img, img, cv::COLOR_BGRA2BGR);
            std::lock_guard<std::mutex> lock(rgb_mutex_);
            latest_rgb_ = img;
        } catch (...) {}
    }

    void depth_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
        try {
            cv::Mat depth = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::TYPE_32FC1)->image;
            std::lock_guard<std::mutex> lock(depth_mutex_);
            latest_depth_ = depth;
        } catch (...) {}
    }

    float get_depth(const cv::Mat& depth_map, const cv::Rect& box) {
        cv::Rect safe_box = box & cv::Rect(0, 0, depth_map.cols, depth_map.rows);
        if (safe_box.width <= 0 || safe_box.height <= 0) return -1.0f;

        cv::Mat roi = depth_map(safe_box);
        std::vector<float> valid_values;
        for (int r = 0; r < roi.rows; r++) {
            for (int c = 0; c < roi.cols; c++) {
                float val = roi.at<float>(r, c);
                if (std::isfinite(val) && val > 0.1f && val < 20.0f)
                    valid_values.push_back(val);
            }
        }
        if (valid_values.empty()) return -1.0f;

        std::sort(valid_values.begin(), valid_values.end());
        return valid_values[valid_values.size() / 2];
    }

    void run_inference(const cv::Mat& frame, const cv::Mat& depth) {
        int orig_w = frame.cols, orig_h = frame.rows;
        int max_dim = std::max(orig_w, orig_h);

        cv::Mat square = cv::Mat::zeros(max_dim, max_dim, CV_8UC3);
        frame.copyTo(square(cv::Rect(0, 0, orig_w, orig_h)));

        cv::Mat blob = cv::dnn::blobFromImage(square, 1.0/255.0, cv::Size(640,640), cv::Scalar(), true, false);
        std::vector<float> input_tensor(1*3*640*640);
        std::memcpy(input_tensor.data(), blob.ptr<float>(), blob.total()*sizeof(float));

        std::array<int64_t,4> input_shape = {1,3,640,640};
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_ort = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor.data(), input_tensor.size(), input_shape.data(), 4);

        const char* input_names[] = {"images"};
        const char* output_names[] = {"output0"};

        auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &input_ort, 1, output_names, 1);
        float* data = outputs[0].GetTensorMutableData<float>();
        int num_detections = 8400;
        float scale = static_cast<float>(max_dim) / 640.0f;

        std::vector<cv::Rect> boxes;
        std::vector<float> confidences;
        std::vector<int> class_ids;

        for (int d = 0; d < num_detections; d++) {
            float cx = data[d];
            float cy = data[num_detections + d];
            float bw = data[2*num_detections + d];
            float bh = data[3*num_detections + d];
            float max_score = 0; int class_id = -1;

            for (size_t c = 0; c < classes_.size(); c++) {
                float score = data[(4+c)*num_detections + d];
                if (score > max_score) { max_score = score; class_id = (int)c; }
            }

            if (max_score > 0.5f && class_id >= 0) {
                int left   = static_cast<int>((cx - 0.5f*bw) * scale);
                int top    = static_cast<int>((cy - 0.5f*bh) * scale);
                int width  = static_cast<int>(bw * scale);
                int height = static_cast<int>(bh * scale);
                boxes.emplace_back(left, top, width, height);
                confidences.push_back(max_score);
                class_ids.push_back(class_id);
            }
        }

        std::vector<int> nms_indices;
        cv::dnn::NMSBoxes(boxes, confidences, 0.5f, 0.4f, nms_indices);

        std::vector<cv::Rect> new_boxes;
        std::vector<float> new_confidences;
        std::vector<int> new_class_ids;
        std::vector<float> new_distances;

        for (int idx : nms_indices) {
            cv::Rect box = boxes[idx] & cv::Rect(0, 0, frame.cols, frame.rows);
            if (box.width <= 0 || box.height <= 0) continue;

            float dist = -1.0f;
            if (!depth.empty())
                dist = get_depth(depth, box);

            new_boxes.push_back(box);
            new_confidences.push_back(confidences[idx]);
            new_class_ids.push_back(class_ids[idx]);
            new_distances.push_back(dist);

            // Topic'e yayınla
            auto msg_out = std_msgs::msg::String();
            msg_out.data = classes_[class_ids[idx]] + "," +
                (dist >= 0 ? std::to_string(dist) : "unknown") + "," +
                std::to_string(confidences[idx]);
            publisher_->publish(msg_out);

            RCLCPP_INFO(this->get_logger(), "Tespit: %s | Mesafe: %.2fm | Conf: %.0f%%",
                classes_[class_ids[idx]].c_str(), dist, confidences[idx] * 100);
        }

        // Sonuçları güncelle
        std::lock_guard<std::mutex> lock(result_mutex_);
        last_boxes_ = new_boxes;
        last_confidences_ = new_confidences;
        last_class_ids_ = new_class_ids;
        last_distances_ = new_distances;
    }

    void show_frame(const cv::Mat& frame) {
        cv::Mat display = frame.clone();

        // Son inference sonuçlarını üstüne çiz
        std::lock_guard<std::mutex> lock(result_mutex_);
        for (size_t i = 0; i < last_boxes_.size(); i++) {
            cv::Rect box = last_boxes_[i] & cv::Rect(0, 0, display.cols, display.rows);
            if (box.width <= 0 || box.height <= 0) continue;

            std::string label = classes_[last_class_ids_[i]];
            float conf = last_confidences_[i];
            float dist = last_distances_[i];

            cv::rectangle(display, box, cv::Scalar(0, 255, 0), 2);

            std::string dist_str = (dist >= 0)
                ? std::to_string(static_cast<int>(dist * 100)) + "cm"
                : "depth yok";
            std::string text = label + " %" + std::to_string(static_cast<int>(conf * 100)) + " " + dist_str;

            int baseline = 0;
            cv::Size text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
            cv::Point text_origin(box.x, std::max(box.y - 5, text_size.height + 5));
            cv::rectangle(display,
                cv::Point(text_origin.x, text_origin.y - text_size.height - 5),
                cv::Point(text_origin.x + text_size.width, text_origin.y + baseline),
                cv::Scalar(0, 255, 0), cv::FILLED);
            cv::putText(display, text, text_origin,
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 2);
        }

        cv::Mat resized;
        cv::resize(display, resized, cv::Size(800, 450));
        cv::imshow("Tabela Detection", resized);
        cv::waitKey(1);
    }

    // Yalniz inference (GPU, bloklayan) yapar. show_frame() burada
    // cagrilmiyor - display_loop() kendi thread'inde calisiyor.
    //
    // DEGISIKLIK: latest_rgb_'nin clone()'u artik HER DONGUDE degil, sadece
    // gercekten INFERENCE_INTERVAL_MS (100ms) dolup inference yapilacaginda
    // yapiliyor. Onceki halde dongu sleep_for(1ms) ile donuyordu ve her
    // donguste (saniyede ~1000 kez!) mutex kilitleyip 1280x720'lik tam
    // frame clone() ediyordu - asil CPU darbogazi buydu (htop'ta tabela_node
    // %100 CPU yiyordu, tek cekirdek tikanmisti). Simdi zaman kontrolu ONCE
    // yapiliyor, clone SADECE zaman dolduysa yapiliyor; aksi halde dongu
    // hemen 5ms uyuyup geri donuyor.
    void inference_loop() {
        auto last_inference = std::chrono::steady_clock::now();
        const int INFERENCE_INTERVAL_MS = 100; // 10 FPS inference

        while (running_) {
            auto now = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_inference).count();

            if (elapsed < INFERENCE_INTERVAL_MS) {
                // Henuz vakti gelmedi - bos bos donup CPU yakmak yerine uyu.
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }

            cv::Mat frame, depth;
            {
                std::lock_guard<std::mutex> lock(rgb_mutex_);
                if (latest_rgb_.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    continue;
                }
                frame = latest_rgb_.clone();
            }
            {
                std::lock_guard<std::mutex> lock(depth_mutex_);
                if (!latest_depth_.empty())
                    depth = latest_depth_.clone();
            }

            last_inference = now;
            run_inference(frame, depth);
        }
    }

    // Yalniz goruntuleme yapar. Inference sonuclarini result_mutex_ uzerinden
    // okur, kendi hizinda (yaklasik 30 FPS) bagimsiz akar - GPU inference
    // suresinden etkilenmez, bu sayede imshow penceresi takilmaz/drop yapmaz.
    void display_loop() {
        const int DISPLAY_INTERVAL_MS = 33; // ~30 FPS

        while (running_) {
            cv::Mat frame;
            {
                std::lock_guard<std::mutex> lock(rgb_mutex_);
                if (latest_rgb_.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    continue;
                }
                frame = latest_rgb_.clone();
            }

            show_frame(frame);

            std::this_thread::sleep_for(std::chrono::milliseconds(DISPLAY_INTERVAL_MS));
        }
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TabelaNode>());
    rclcpp::shutdown();
    return 0;
}