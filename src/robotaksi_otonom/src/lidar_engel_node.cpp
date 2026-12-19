// Lidar ile engel tespiti ve anlik rota planlayarak engelden kacma.
//
// Gercek aractaki sistemle ayni arayuz:
//   * direksiyon: /command/angle (std_msgs/Int32, 90 = duz, >90 saga) -> mux'ta en yuksek oncelik.
//     Sadece manevra sirasinda yayinlanir; yayin kesilince mux serit takibine doner.
//   * hiz: speed_on / brake_on servisleri (std_srvs/Trigger)
//   * durum: /engel/durum (std_msgs/Bool) - engel algilandi mi
//
// Akis:
//   1. /lidar/points'ten zemin ve arac ustu noktalar atilir; aracin onundeki sag serit
//      koridorundaki noktalar 2B izgarada kumelenir. Zemin her taramada duzlem olarak
//      hesaplanir (arac yalpalasa da zemin engel sanilmaz). Cok genis ya da cok uzun kumeler
//      (yol sinirindaki cevre dubalari gibi) engel sayilmaz.
//   2. Engel tetik mesafesine girince sol serit (engel boyunca) bos mu bakilir.
//      Bossa: odom cercevesinde "sola gec -> engelin yanindan gec -> geri don" rotasi
//      engelin olculen konumu/boyuna gore hesaplanir (anlik rota). Arac yaklastikca
//      engelin arka kenari daha iyi gorulur ve rota guncellenir.
//      Doluysa: fren, yol acilinca devam.
//   3. Rota pure pursuit ile takip edilir; teker acisi araca giden komut birimine cevrilir.
//   4. Donus bitince yayin kesilir.
//
// Koordinatlar: lidar cercevesi (X ileri, Y sol). Rota: odom cercevesi.

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <algorithm>
#include <cmath>
#include <deque>
#include <mutex>
#include <optional>
#include <queue>
#include <vector>

struct Kume {
  double x_min, x_max, y_min, y_max;  // lidar cercevesi
  int n;
};

class LidarEngelNode : public rclcpp::Node
{
  enum class Durum { SERBEST, KACIS, BEKLE };

public:
  LidarEngelNode() : Node("lidar_engel_node")
  {
    // --- Geometri ---
    lidar_x_ = declare_parameter<double>("lidar_x_from_base", 0.45);     // lidar, base_link'in ne kadar onunde
    lidar_h_ = declare_parameter<double>("lidar_height", 1.235);         // lidar yerden yukseklik
    wheel_base_ = declare_parameter<double>("wheel_base", 1.5);
    car_front_ = declare_parameter<double>("car_front_from_base", 1.82);
    car_rear_ = declare_parameter<double>("car_rear_from_base", 0.32);
    lane_width_ = declare_parameter<double>("lane_width", 2.9);           // serit merkezleri arasi
    corridor_half_ = declare_parameter<double>("corridor_half_width", 1.0);
    self_half_width_ = declare_parameter<double>("self_half_width", 0.85);   // kendi govde filtresi
    // --- Tespit ---
    z_min_ = declare_parameter<double>("min_obstacle_height", 0.15);      // yerden
    z_max_ = declare_parameter<double>("max_obstacle_height", 1.8);
    range_ = declare_parameter<double>("detect_range", 14.0);
    cell_ = declare_parameter<double>("grid_cell", 0.2);
    min_pts_ = declare_parameter<int>("min_cluster_points", 4);
    max_width_ = declare_parameter<double>("max_obstacle_width", 2.6);    // daha genisi yol siniri
    max_length_ = declare_parameter<double>("max_obstacle_length", 4.0);  // daha uzunu yol kenari
    side_band_ = declare_parameter<double>("side_band", 8.0);             // kumeleme bandi (+/- y)
    trigger_ = declare_parameter<double>("trigger_distance", 9.0);        // arac onunden engele
    min_gap_ = declare_parameter<double>("min_maneuver_distance", 3.5);   // bundan yakinsa fren
    // --- Manevra ---
    shift_len_min_ = declare_parameter<double>("min_shift_length", 5.0);
    return_len_ = declare_parameter<double>("return_length", 10.0);
    pass_margin_ = declare_parameter<double>("pass_margin", 1.5);
    lookahead_ = declare_parameter<double>("lookahead", 4.5);
    // --- Komut birimi (sim_arac_arayuzu_node ile ayni olmali) ---
    steer_center_ = declare_parameter<double>("steer_center", 92.0);
    steer_range_ = declare_parameter<double>("steer_range", 73.0);
    max_wheel_deg_ = declare_parameter<double>("max_wheel_angle_deg", 31.5);

    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "/lidar/points", rclcpp::SensorDataQoS(),
      std::bind(&LidarEngelNode::cloudCallback, this, std::placeholders::_1));
    // Rota planlayicinin rotasi ve aracin dunya konumu: varsa "kendi seridim" rota boyunca secilir
    rota_sub_ = create_subscription<nav_msgs::msg::Path>(
      "/rota/path", 1, [this](const nav_msgs::msg::Path::SharedPtr m) {
        std::vector<std::array<double, 2>> p;
        for (auto &ps : m->poses) p.push_back({ps.pose.position.x, ps.pose.position.y});
        std::lock_guard<std::mutex> lock(mtx_);
        rota_ = p; rota_stamp_ = now();
      });
    gt_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/ground_truth/odom", 10, [this](const nav_msgs::msg::Odometry::SharedPtr m) {
        const auto &q = m->pose.pose.orientation;
        double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        std::lock_guard<std::mutex> lock(mtx_);
        gt_pose_ = std::array<double, 3>{m->pose.pose.position.x, m->pose.pose.position.y, yaw};
      });
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odom", 10, std::bind(&LidarEngelNode::odomCallback, this, std::placeholders::_1));

    angle_pub_ = create_publisher<std_msgs::msg::Int32>("/command/angle", 10);
    durum_pub_ = create_publisher<std_msgs::msg::Bool>("/engel/durum", 10);
    state_pub_ = create_publisher<std_msgs::msg::String>("/engel/state", 10);
    path_pub_ = create_publisher<nav_msgs::msg::Path>("/engel/rota", 1);

    speed_client_ = create_client<std_srvs::srv::Trigger>("speed_on");
    brake_client_ = create_client<std_srvs::srv::Trigger>("brake_on");

    timer_ = create_wall_timer(std::chrono::milliseconds(100), std::bind(&LidarEngelNode::control, this));
    RCLCPP_INFO(get_logger(), "Lidar engel node basladi (tetik %.1f m, serit genisligi %.1f m)", trigger_, lane_width_);
  }

private:
  // ---------------- Parametreler ----------------
  double lidar_x_, lidar_h_, wheel_base_, car_front_, car_rear_, lane_width_, corridor_half_, self_half_width_;
  double z_min_, z_max_, range_, cell_, max_width_, max_length_, side_band_, trigger_, min_gap_;
  int min_pts_;
  double shift_len_min_, return_len_, pass_margin_, lookahead_;
  double steer_center_, steer_range_, max_wheel_deg_;

  // ---------------- ROS ----------------
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr angle_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr durum_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr speed_client_, brake_client_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::mutex mtx_;
  std::vector<Kume> kumeler_;          // son taramadaki engel adaylari (genislik filtresinden gecen)
  bool have_cloud_{false};
  std::optional<std::array<double, 3>> pose_;     // odom x, y, yaw
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr rota_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr gt_sub_;
  std::vector<std::array<double, 2>> rota_;       // map cercevesi
  rclcpp::Time rota_stamp_{0, 0, RCL_ROS_TIME};
  std::optional<std::array<double, 3>> gt_pose_;  // map x, y, yaw

  // ---------------- Manevra durumu ----------------
  Durum durum_{Durum::SERBEST};
  double x0_{0}, y0_{0}, yaw0_{0};   // manevra baslangici (odom)
  // Rota tabanli manevra: kacis, waypoint rotasinin (serit ortasi, map) sola kaydirilmis hali
  bool use_base_{false};
  std::vector<std::array<double, 2>> base_;   // map cercevesi
  std::vector<double> base_s_;                // yay uzunlugu
  double base_s0_{0};                         // manevra basinda aracin rota uzerindeki s'i

  // (x, y) noktasinin rota uzerindeki izdusumu: yay uzunlugu s ve isaretli yanal d (sol +)
  std::pair<double, double> proj(double x, double y) const
  {
    double best = 1e18, bs = 0, bd = 0;
    for (size_t i = 0; i + 1 < base_.size(); ++i) {
      const double ax = base_[i][0], ay = base_[i][1];
      const double ex = base_[i + 1][0] - ax, ey = base_[i + 1][1] - ay;
      const double L2 = ex * ex + ey * ey;
      if (L2 <= 0) continue;
      const double t = std::clamp(((x - ax) * ex + (y - ay) * ey) / L2, 0.0, 1.0);
      const double px = ax + t * ex - x, py = ay + t * ey - y;
      const double dist2 = px * px + py * py;
      if (dist2 < best) {
        best = dist2;
        const double L = std::sqrt(L2);
        bs = base_s_[i] + t * L;
        bd = (ex * (y - ay) - ey * (x - ax)) / L;   // capraz carpim: sol pozitif
      }
    }
    return {bs, bd};
  }

  // Rota uzerinde s'deki nokta ve yonu (uclarin otesi dogrusal uzatilir)
  std::array<double, 3> at(double s_abs) const
  {
    size_t i = 0;
    while (i + 2 < base_.size() && base_s_[i + 1] < s_abs) ++i;
    const double ax = base_[i][0], ay = base_[i][1];
    const double ex = base_[i + 1][0] - ax, ey = base_[i + 1][1] - ay;
    const double L = std::max(1e-6, std::hypot(ex, ey));
    const double t = (s_abs - base_s_[i]) / L;
    return {ax + t * ex, ay + t * ey, std::atan2(ey, ex)};
  }
  double s_shift_end_{0}, s_hold_end_{0}, s_end_{0};
  double obs_s_front_{0}, obs_s_back_{0};
  int clear_count_{0};

  // ======================================================================
  // Lidar: zemin ayikla, koridordaki noktalari kumele
  // ======================================================================
  void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    // Butun gecerli noktalar
    std::vector<std::array<double, 3>> all;
    all.reserve(msg->width * msg->height);
    sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x"), iy(*msg, "y"), iz(*msg, "z");
    for (; ix != ix.end(); ++ix, ++iy, ++iz) {
      const double x = *ix, y = *iy, z = *iz;
      if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) all.push_back({x, y, z});
    }

    // Zemin duzlemi z = a*x + b*y + c (her taramada). Arac yalpalasa da (roll/pitch)
    // zemin dogru ayiklanir. Baslangic: duz zemin, lidar yuksekliginde.
    double a = 0, b = 0, c = -lidar_h_;
    for (int it = 0; it < 3; ++it) {
      const double tol = (it == 0) ? 0.30 : 0.08;
      double Sxx = 0, Sxy = 0, Sx = 0, Syy = 0, Sy = 0, N = 0, Sxz = 0, Syz = 0, Sz = 0;
      for (auto &p : all) {
        const double r = std::hypot(p[0], p[1]);
        if (r > 20.0) continue;
        if (std::fabs(p[2] - (a * p[0] + b * p[1] + c)) > tol) continue;
        Sxx += p[0] * p[0]; Sxy += p[0] * p[1]; Sx += p[0];
        Syy += p[1] * p[1]; Sy += p[1]; N += 1;
        Sxz += p[0] * p[2]; Syz += p[1] * p[2]; Sz += p[2];
      }
      if (N < 50) break;
      // 3x3 normal denklemler (Cramer)
      const double A[3][3] = {{Sxx, Sxy, Sx}, {Sxy, Syy, Sy}, {Sx, Sy, N}};
      const double B[3] = {Sxz, Syz, Sz};
      auto det3 = [](const double M[3][3]) {
        return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
               M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
               M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
      };
      const double D = det3(A);
      if (std::fabs(D) < 1e-9) break;
      double sol[3];
      for (int k = 0; k < 3; ++k) {
        double M[3][3];
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) M[i][j] = (j == k) ? B[i] : A[i][j];
        sol[k] = det3(M) / D;
      }
      // Makul olmayan egimleri reddet (> ~10 derece)
      if (std::fabs(sol[0]) > 0.18 || std::fabs(sol[1]) > 0.18) break;
      a = sol[0]; b = sol[1]; c = sol[2];
    }

    std::vector<std::array<double, 2>> pts;
    // Genis bant: yol kenarindaki duba dizileri butun halinde kumelensin (dar bantta kesilip
    // kisa parcalara bolunurlerse engel sanilirlar). Serit secimi kumelemeden SONRA yapilir.
    const double ylo = -side_band_, yhi = side_band_;
    for (auto &p : all) {
      const double x = p[0], y = p[1];
      const double h = p[2] - (a * x + b * y + c);    // zeminden yukseklik
      if (h < z_min_ || h > z_max_) continue;
      if (x < 0.5 || x > range_ + lidar_x_) continue;
      // Aracin kendi govdesi (on cam koseleri vb.) - govde kutusunun icindeki noktalari at
      if (x < car_front_ - lidar_x_ + 0.05 && std::fabs(y) < self_half_width_) continue;
      if (y < ylo || y > yhi) continue;
      pts.push_back({x, y});
    }

    // 2B izgarada baglantili bilesenler
    const int nx = static_cast<int>((range_ + lidar_x_) / cell_) + 2;
    const int ny = static_cast<int>((yhi - ylo) / cell_) + 2;
    std::vector<int> grid(nx * ny, 0);
    for (auto &p : pts) {
      int gx = static_cast<int>(p[0] / cell_), gy = static_cast<int>((p[1] - ylo) / cell_);
      if (gx >= 0 && gx < nx && gy >= 0 && gy < ny) grid[gy * nx + gx]++;
    }
    std::vector<int> label(nx * ny, -1);
    std::vector<Kume> kumeler;
    for (int i = 0; i < nx * ny; ++i) {
      if (!grid[i] || label[i] >= 0) continue;
      Kume k{1e9, -1e9, 1e9, -1e9, 0};
      std::queue<int> q; q.push(i); label[i] = static_cast<int>(kumeler.size());
      while (!q.empty()) {
        int c = q.front(); q.pop();
        int cx = c % nx, cy = c / nx;
        k.n += grid[c];
        k.x_min = std::min(k.x_min, cx * cell_); k.x_max = std::max(k.x_max, (cx + 1) * cell_);
        k.y_min = std::min(k.y_min, ylo + cy * cell_); k.y_max = std::max(k.y_max, ylo + (cy + 1) * cell_);
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            int xx = cx + dx, yy = cy + dy;
            if (xx < 0 || xx >= nx || yy < 0 || yy >= ny) continue;
            int j = yy * nx + xx;
            if (grid[j] && label[j] < 0) { label[j] = label[i]; q.push(j); }
          }
      }
      kumeler.push_back(k);
    }
    std::vector<Kume> engeller;
    for (auto &k : kumeler) {
      if (k.n < min_pts_) continue;
      if (k.y_max - k.y_min > max_width_) continue;   // yol siniri (onumuzde enine uzanan duba dizisi)
      if (k.x_max - k.x_min > max_length_) continue;  // yol kenari boyunca uzanan duba dizisi (arac acili gorunce)
      engeller.push_back(k);
    }
    std::lock_guard<std::mutex> lock(mtx_);
    kumeler_ = engeller;
    have_cloud_ = true;
  }

  void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    const auto &q = msg->pose.pose.orientation;
    double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    std::lock_guard<std::mutex> lock(mtx_);
    pose_ = std::array<double, 3>{msg->pose.pose.position.x, msg->pose.pose.position.y, yaw};
  }

  // ======================================================================
  // Yardimcilar
  // ======================================================================
  // Rota: manevra baslangic cercevesinde boyuna s, yanal d(s) (sola pozitif)
  double lateral(double s) const
  {
    const double W = lane_width_;
    if (s <= 0) return 0;
    if (s < s_shift_end_) return W * 0.5 * (1 - std::cos(M_PI * s / s_shift_end_));
    if (s < s_hold_end_) return W;
    if (s < s_end_) return W * 0.5 * (1 + std::cos(M_PI * (s - s_hold_end_) / (s_end_ - s_hold_end_)));
    return 0;
  }

  // Lidar cercevesindeki bir kume, aracin kendi seridinde mi?
  // Kume aracin kendi seridinde mi?
  //  * Rota (ve dunya konumu) varsa: kumenin aracin onunde kalan kismindan herhangi bir
  //    noktasi rotaya corridor_half'tan yakin mi (viraj ve kavsaklarda da dogru serit).
  //  * Yoksa: aracin tam onu, +/- corridor_half (duz yol varsayimi).
  bool kendiSeritte(const Kume &k, const std::vector<std::array<double, 2>> &rota,
                    const std::optional<std::array<double, 3>> &gt) const
  {
    if (rota.size() < 2 || !gt)
      return k.y_max > -corridor_half_ && k.y_min < corridor_half_;
    const double c = std::cos((*gt)[2]), s = std::sin((*gt)[2]);
    for (double lx = k.x_min; lx <= k.x_max + 1e-6; lx += 0.2)
      for (double ly = k.y_min; ly <= k.y_max + 1e-6; ly += 0.2) {
        const double bx = lx + lidar_x_;           // base_link cercevesi
        const double mx = (*gt)[0] + c * bx - s * ly, my = (*gt)[1] + s * bx + c * ly;
        for (size_t i = 0; i + 1 < rota.size(); ++i) {
          const double ax = rota[i][0], ay = rota[i][1], ex = rota[i + 1][0] - ax, ey = rota[i + 1][1] - ay;
          const double L2 = ex * ex + ey * ey;
          const double t = L2 > 0 ? std::clamp(((mx - ax) * ex + (my - ay) * ey) / L2, 0.0, 1.0) : 0.0;
          if (std::hypot(mx - ax - t * ex, my - ay - t * ey) < corridor_half_) return true;
        }
      }
    return false;
  }

  // Sol seritte [x_from, x_to] (lidar x) araliginda gecerli bir engel kumesi var mi?
  // (Ham noktalar degil kumeler: yol kenarindaki uzun duba dizisi sol seridi dolu gostermesin)
  bool solSeritDolu(const std::vector<Kume> &kumeler, double x_from, double x_to) const
  {
    for (auto &k : kumeler)
      if (k.x_max >= x_from && k.x_min <= x_to &&
          k.y_max > lane_width_ - corridor_half_ && k.y_min < lane_width_ + corridor_half_)
        return true;
    return false;
  }

  int toCommand(double wheel_rad) const
  {
    // saga donus = negatif teker acisi (ROS) -> komut > merkez
    double cmd = steer_center_ - (wheel_rad * 180.0 / M_PI) / max_wheel_deg_ * steer_range_;
    return static_cast<int>(std::lround(std::clamp(cmd, 25.0, 165.0)));
  }

  void callService(rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr c)
  {
    if (c->service_is_ready())
      c->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  }

  void setState(Durum d, const std::string &why)
  {
    if (d == durum_) return;
    static const char *names[] = {"SERBEST", "KACIS", "BEKLE"};
    RCLCPP_WARN(get_logger(), "%s -> %s (%s)", names[static_cast<int>(durum_)], names[static_cast<int>(d)], why.c_str());
    durum_ = d;
    std_msgs::msg::String m; m.data = names[static_cast<int>(d)];
    state_pub_->publish(m);
  }

  void publishPath()
  {
    if (use_base_) {
      nav_msgs::msg::Path path;
      path.header.frame_id = "map";
      path.header.stamp = now();
      for (double t = 0; t <= s_end_ + 2.0; t += 0.5) {
        const auto b = at(base_s0_ + t);
        const double d = lateral(t);
        geometry_msgs::msg::PoseStamped p;
        p.header = path.header;
        p.pose.position.x = b[0] - std::sin(b[2]) * d;
        p.pose.position.y = b[1] + std::cos(b[2]) * d;
        p.pose.orientation.w = 1.0;
        path.poses.push_back(p);
      }
      path_pub_->publish(path);
      return;
    }
    nav_msgs::msg::Path path;
    path.header.frame_id = "odom";
    path.header.stamp = now();
    const double c = std::cos(yaw0_), s = std::sin(yaw0_);
    for (double t = 0; t <= s_end_ + 2.0; t += 0.5) {
      geometry_msgs::msg::PoseStamped p;
      p.header = path.header;
      const double d = lateral(t);
      p.pose.position.x = x0_ + c * t - s * d;
      p.pose.position.y = y0_ + s * t + c * d;
      p.pose.orientation.w = 1.0;
      path.poses.push_back(p);
    }
    path_pub_->publish(path);
  }

  // Engel konumuna gore rotayi (yeniden) hesapla. s degerleri base_link icin, baslangictan.
  void planla(double s_now_base, double obs_front_base, double obs_back_base)
  {
    obs_s_front_ = obs_front_base;
    obs_s_back_ = std::max(obs_s_back_, obs_back_base);
    // Aracin on ucu engelin on yuzune varmadan tamamen yan seritte olsun
    s_shift_end_ = std::max(shift_len_min_, obs_s_front_ - car_front_ - 0.5);
    s_shift_end_ = std::max(s_shift_end_, s_now_base + 1.0);
    // Aracin arka ucu engeli gecince + pay
    s_hold_end_ = std::max(s_shift_end_ + 0.5, obs_s_back_ + car_rear_ + pass_margin_);
    s_end_ = s_hold_end_ + return_len_;
  }

  // Rota tabanli kacis: waypoint rotasi + yanal kayma profili lateral(s), dunya konumuyla takip
  void kacisRotaTabanli(const std::vector<Kume> &kumeler, const std::array<double, 3> &gt)
  {
    const auto [s_abs, d_act] = proj(gt[0], gt[1]);
    const double s_now = s_abs - base_s0_;
    const auto b_now = at(s_abs);
    const double yaw_rel = std::remainder(gt[2] - b_now[2], 2 * M_PI);
    const double c0 = std::cos(gt[2]), s0 = std::sin(gt[2]);

    // Engelin arka kenarini, yanindan gecerken gordukce guncelle (sadece ayni engel)
    for (auto &k : kumeler) {
      const double cy = (k.y_min + k.y_max) / 2;
      auto toMap = [&](double lx) {
        const double bx = lx + lidar_x_;
        return proj(gt[0] + c0 * bx - s0 * cy, gt[1] + s0 * bx + c0 * cy);
      };
      const auto [sf, df] = toMap(k.x_min);
      const auto [sb, db] = toMap(k.x_max);
      const double front = sf - base_s0_, back = sb - base_s0_;
      const bool seritte = std::fabs((df + db) / 2) < corridor_half_;
      const bool ayni_engel = front > obs_s_front_ - 1.0 && back < obs_s_front_ + max_length_;
      if (seritte && ayni_engel && back > obs_s_back_ + 0.2 && s_now < s_hold_end_) {
        planla(s_now, obs_s_front_, back);
        RCLCPP_INFO(get_logger(), "Rota guncellendi: engel arka kenari %.1f m, donus %.1f m'de biter", obs_s_back_, s_end_);
      }
    }
    publishPath();

    // Bitti mi? Serit ortasina hizalaninca (yanal < 0.3 m, yon < 5 derece) waypoint takibine birak
    const bool hizali = std::fabs(d_act) < 0.3 && std::fabs(yaw_rel) < 5.0 * M_PI / 180.0;
    if (s_now > s_end_ + 0.5 && (hizali || s_now > s_end_ + 8.0)) {
      setState(Durum::SERBEST, hizali ? "manevra tamam, serit ortasina donuldu" : "manevra tamam (hizalama zaman asimi)");
      return;   // /command/angle yayini kesilir -> mux pure pursuit'e doner
    }

    // Pure pursuit: kacis rotasi uzerinde lookahead noktasi
    const double s_la = s_now + lookahead_;
    const auto b = at(base_s0_ + s_la);
    const double d_la = lateral(s_la);
    const double tx_m = b[0] - std::sin(b[2]) * d_la - gt[0];
    const double ty_m = b[1] + std::cos(b[2]) * d_la - gt[1];
    const double fx = c0 * tx_m + s0 * ty_m, fy = -s0 * tx_m + c0 * ty_m;
    const double Ld = std::max(0.5, std::hypot(fx, fy));
    const double wheel = std::atan2(2.0 * wheel_base_ * std::sin(std::atan2(fy, fx)), Ld);
    std_msgs::msg::Int32 cmd; cmd.data = toCommand(wheel);
    angle_pub_->publish(cmd);
  }

  // ======================================================================
  // Kontrol dongusu (10 Hz)
  // ======================================================================
  void control()
  {
    std::vector<Kume> kumeler;
    std::optional<std::array<double, 3>> pose, gt;
    std::vector<std::array<double, 2>> rota;
    {
      std::lock_guard<std::mutex> lock(mtx_);
      if (!have_cloud_) return;
      kumeler = kumeler_; pose = pose_; gt = gt_pose_;
      // Rota sadece manevra disinda ve tazeyse kullanilir (manevrada rota zaten serit disi)
      if (durum_ != Durum::KACIS && (now() - rota_stamp_).seconds() < 1.0) rota = rota_;
    }
    if (!pose) return;

    // Kendi seritteki en yakin engel (lidar cercevesi)
    std::optional<Kume> en_yakin;
    for (auto &k : kumeler)
      if (kendiSeritte(k, rota, gt) && (!en_yakin || k.x_min < en_yakin->x_min)) en_yakin = k;
    std_msgs::msg::Bool db; db.data = en_yakin.has_value();
    durum_pub_->publish(db);

    // Arac onunden engele mesafe
    const double gap = en_yakin ? (en_yakin->x_min + lidar_x_ - car_front_) : 1e9;

    if (durum_ == Durum::SERBEST || durum_ == Durum::BEKLE) {
      if (!en_yakin || gap > trigger_) {
        if (durum_ == Durum::BEKLE && ++clear_count_ > 10) { callService(speed_client_); setState(Durum::SERBEST, "yol acildi"); }
        return;
      }
      // Sol serit engel boyunca + donus mesafesi kadar bos mu?
      const double x_from = std::max(0.5, en_yakin->x_min - 6.0);
      const double x_to = en_yakin->x_max + car_rear_ + pass_margin_ + return_len_;
      const bool dolu = solSeritDolu(kumeler, x_from, x_to);
      if (dolu || gap < min_gap_) {
        clear_count_ = 0;
        callService(brake_client_);
        setState(Durum::BEKLE, dolu ? "sol serit dolu" : "engel cok yakin");
        return;
      }
      // Manevra baslat.
      obs_s_back_ = 0;
      use_base_ = rota.size() >= 2 && gt.has_value();
      if (use_base_) {
        // Rota tabanli: taban cizgi = waypoint rotasi (serit ortasi). Donus tam serit ortasina oturur.
        base_ = rota;
        base_s_.assign(base_.size(), 0.0);
        for (size_t i = 1; i < base_.size(); ++i)
          base_s_[i] = base_s_[i - 1] + std::hypot(base_[i][0] - base_[i - 1][0], base_[i][1] - base_[i - 1][1]);
        base_s0_ = proj((*gt)[0], (*gt)[1]).first;
        const double c0 = std::cos((*gt)[2]), s0 = std::sin((*gt)[2]);
        const double cy = (en_yakin->y_min + en_yakin->y_max) / 2;
        auto toMapS = [&](double lx) {
          const double bx = lx + lidar_x_;
          return proj((*gt)[0] + c0 * bx - s0 * cy, (*gt)[1] + s0 * bx + c0 * cy).first - base_s0_;
        };
        planla(0.0, toMapS(en_yakin->x_min), toMapS(en_yakin->x_max));
      } else {
        // Yedek: rota yoksa aracin o anki yonune gore duz cizgi (odom)
        x0_ = (*pose)[0]; y0_ = (*pose)[1]; yaw0_ = (*pose)[2];
        planla(0.0, en_yakin->x_min + lidar_x_, en_yakin->x_max + lidar_x_);
      }
      if (durum_ == Durum::BEKLE) callService(speed_client_);
      setState(Durum::KACIS, "engel " + std::to_string(gap).substr(0, 4) + " m");
      RCLCPP_INFO(get_logger(), "Rota: sola gecis %.1f m, yanindan gecis %.1f m'ye kadar, donus %.1f m'de biter",
                  s_shift_end_, s_hold_end_, s_end_);
    }

    if (durum_ != Durum::KACIS) return;

    if (use_base_ && gt) {
      kacisRotaTabanli(kumeler, *gt);
      return;
    }

    // Su anki konum, manevra cercevesinde (s boyuna, d yanal)
    const double dx = (*pose)[0] - x0_, dy = (*pose)[1] - y0_;
    const double c = std::cos(yaw0_), s = std::sin(yaw0_);
    const double s_now = c * dx + s * dy;
    const double yaw_rel = std::remainder((*pose)[2] - yaw0_, 2 * M_PI);

    // Engel hala gorunuyorsa (artik aracin sag tarafinda) arka kenarini guncelle -> rota guncellenir
    for (auto &k : kumeler) {
      // Lidar cercevesindeki kume merkezini manevra cercevesine cevir
      const double kx = (k.x_min + k.x_max) / 2 + lidar_x_, ky = (k.y_min + k.y_max) / 2;
      const double d_now = lateral(s_now);
      // arac yan seritteyken orijinal serit, araca gore yaklasik -d kadar sagda
      const double ky_orig = ky + d_now;      // basitlestirilmis (yaw_rel kucuk kabul)
      if (std::fabs(ky_orig) < corridor_half_ && kx > -car_rear_) {
        const double front = s_now + k.x_min + lidar_x_;
        const double back = s_now + k.x_max + lidar_x_;
        // Sadece ayni engelin bolgesindeki kumeler (ilerideki baska nesneler bu rotayi uzatmaz;
        // donusten sonra yeni engel olarak ele alinir)
        const bool ayni_engel = front > obs_s_front_ - 1.0 && back < obs_s_front_ + max_length_;
        if (ayni_engel && back > obs_s_back_ + 0.2 && s_now < s_hold_end_) {
          planla(s_now, obs_s_front_, back);
          RCLCPP_INFO(get_logger(), "Rota guncellendi: engel arka kenari %.1f m, donus %.1f m'de biter "
                      "[kume x %.2f..%.2f y %.2f..%.2f n=%d]", obs_s_back_, s_end_, k.x_min, k.x_max, k.y_min, k.y_max, k.n);
        }
      }
    }
    publishPath();

    // Bitti mi?
    if (s_now > s_end_ + 0.5) {
      setState(Durum::SERBEST, "manevra tamam, serite donuldu");
      return;   // /command/angle yayini kesilir -> mux serit takibine doner
    }

    // Pure pursuit: rota uzerinde lookahead noktasi
    const double s_la = s_now + lookahead_;
    const double d_la = lateral(s_la);
    // Hedef nokta, aracin cercevesinde
    const double d_now_actual = -s * dx + c * dy;          // su anki yanal konum
    const double ex = s_la - s_now, ey = d_la - d_now_actual;
    const double tx = std::cos(-yaw_rel) * ex - std::sin(-yaw_rel) * ey;
    const double ty = std::sin(-yaw_rel) * ex + std::cos(-yaw_rel) * ey;
    const double Ld = std::hypot(tx, ty);
    const double alpha = std::atan2(ty, tx);
    const double wheel = std::atan2(2.0 * wheel_base_ * std::sin(alpha), Ld);
    std_msgs::msg::Int32 cmd; cmd.data = toCommand(wheel);
    angle_pub_->publish(cmd);
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<LidarEngelNode>());
  rclcpp::shutdown();
  return 0;
}
