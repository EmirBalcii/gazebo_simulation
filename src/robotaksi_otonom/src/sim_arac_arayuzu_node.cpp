// Simulasyon arac arayuzu: gercek aractaki serial_comm_node'un yerine gecer.
//
// Disariya serial_comm_node ile AYNI arayuzu sunar:
//   abone  : /steering_angle_topic (std_msgs/Int32, 90 = duz, >90 saga, <90 sola)
//   servis : speed_on  (std_srvs/Trigger)  -> mod 201 (GAZ)
//            brake_on  (std_srvs/Trigger)  -> mod 202 (FREN)
//   yayin  : /serial_comm/ready (std_msgs/Bool, transient_local)
// Teensy'ye byte gondermek yerine Gazebo'daki Ackermann eklentisine /cmd_vel yayinlar.
//
// Direksiyon: serial_comm_node'daki quantizeSteering ile ayni nicemleme (25..165,
// 5'lik bloklar, blok*5+2). Nicemlenmis deger tekerlek acisina dogrusal cevrilir:
//   teker_acisi = (q - steer_center) / steer_range * max_wheel_angle_deg
// Ackermann eklentisi Twist bekledigi icin teker acisi yaw hizina cevrilir:
//   angular.z = -v * tan(teker_acisi) / wheel_base     (saga donus = negatif)

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <geometry_msgs/msg/twist.hpp>

#include <cmath>
#include <mutex>
#include <chrono>

// serial_comm_node ile birebir ayni
static uint16_t quantizeSteering(int data)
{
    data = std::ceil(data);

    if (data <= 25)  return 25;
    if (data >= 165) return 165;

    int block = data / 5;
    return static_cast<uint16_t>(block * 5 + 2);
}

class SimAracArayuzuNode : public rclcpp::Node
{
public:
    SimAracArayuzuNode() : Node("sim_arac_arayuzu_node")
    {
        speed_ = declare_parameter<double>("speed", 1.5);                  // GAZ modunda hiz [m/s]
        wheel_base_ = declare_parameter<double>("wheel_base", 1.5);        // URDF ile ayni [m]
        // 90 komutu nicemlenince 92 olur; 92 = duz kabul edilir
        steer_center_ = declare_parameter<double>("steer_center", 92.0);
        steer_range_ = declare_parameter<double>("steer_range", 73.0);     // 165 - 92
        // steer_range kadar komut -> bu kadar teker acisi. URDF'teki steer_limit = 0.55 rad = 31.5 derece.
        // Gercek aracin Teensy/direksiyon oranini biliyorsan burayi ona gore ayarla.
        max_wheel_angle_deg_ = declare_parameter<double>("max_wheel_angle_deg", 31.5);
        int start_mode = declare_parameter<int>("start_mode", 201);       // gercek arac 201 ile basliyor
        current_mode_ = static_cast<uint16_t>(start_mode);

        cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);

        steering_sub_ = create_subscription<std_msgs::msg::Int32>(
            "/steering_angle_topic", 10,
            std::bind(&SimAracArayuzuNode::steeringCallback, this, std::placeholders::_1));

        speed_srv_ = create_service<std_srvs::srv::Trigger>(
            "speed_on",
            std::bind(&SimAracArayuzuNode::speedService, this, std::placeholders::_1, std::placeholders::_2));
        brake_srv_ = create_service<std_srvs::srv::Trigger>(
            "brake_on",
            std::bind(&SimAracArayuzuNode::brakeService, this, std::placeholders::_1, std::placeholders::_2));

        // serial_comm_node'daki 20 ms direksiyon zamanlayicisinin karsiligi
        timer_ = create_wall_timer(std::chrono::milliseconds(20),
                                   std::bind(&SimAracArayuzuNode::timerCallback, this));

        rclcpp::QoS qos_latched(1);
        qos_latched.transient_local();
        ready_pub_ = create_publisher<std_msgs::msg::Bool>("/serial_comm/ready", qos_latched);
        std_msgs::msg::Bool ready_msg;
        ready_msg.data = true;
        ready_pub_->publish(ready_msg);

        RCLCPP_INFO(get_logger(),
            "Sim arac arayuzu basladi - hiz %.2f m/s, mod %u, max teker acisi %.1f derece - READY yayinlandi",
            speed_, current_mode_, max_wheel_angle_deg_);
    }

private:
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
    rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr steering_sub_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr speed_srv_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr brake_srv_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr ready_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    double speed_, wheel_base_, steer_center_, steer_range_, max_wheel_angle_deg_;
    int last_steering_{90};
    uint16_t current_mode_{201};
    std::mutex mutex_;

    void steeringCallback(const std_msgs::msg::Int32::SharedPtr msg)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        last_steering_ = msg->data;
    }

    void timerCallback()
    {
        int steering;
        uint16_t mode;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            steering = last_steering_;
            mode = current_mode_;
        }
        const uint16_t q = quantizeSteering(steering);
        const double wheel_deg = (q - steer_center_) / steer_range_ * max_wheel_angle_deg_;
        const double wheel_rad = wheel_deg * M_PI / 180.0;

        geometry_msgs::msg::Twist cmd;
        if (mode == 201) {
            cmd.linear.x = speed_;
            cmd.angular.z = -speed_ * std::tan(wheel_rad) / wheel_base_;
        }
        // 202 (FREN): sifir hiz
        cmd_pub_->publish(cmd);
    }

    void speedService(const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                      std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        bool changed;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            changed = (current_mode_ != 201);
            current_mode_ = 201;
        }
        response->success = true;
        response->message = "Speed active";
        if (changed) RCLCPP_WARN(get_logger(), "MODE -> 201 (GAZ)");
    }

    void brakeService(const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                      std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        bool changed;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            changed = (current_mode_ != 202);
            current_mode_ = 202;
        }
        response->success = true;
        response->message = "Brake active";
        if (changed) RCLCPP_WARN(get_logger(), "MODE -> 202 (FREN)");
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<SimAracArayuzuNode>());
    rclcpp::shutdown();
    return 0;
}
