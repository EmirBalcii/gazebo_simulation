// Aci kaynaklari arasinda oncelik secen mux (gercek aractaki dugum, degistirilmedi).
// Simulasyonda /command/angle ve /pure_pursuit/angle hic gelmez; zaman asimi
// mantigi sayesinde mux kendiliginden /lane/angle'i /steering_angle_topic'e aktarir.

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_msgs/msg/bool.hpp>
#include <chrono>
#include <optional>

using namespace std::chrono_literals;

class MuxNode : public rclcpp::Node
{
public:
    MuxNode() : Node("mux_node")
    {
        // Timeout parametreleri
        this->declare_parameter<double>("command_timeout_sec", 1.5);
        this->declare_parameter<double>("pure_pursuit_timeout_sec", 1.0);

        command_timeout_ = this->get_parameter("command_timeout_sec").as_double();
        pure_pursuit_timeout_ = this->get_parameter("pure_pursuit_timeout_sec").as_double();

        // 1. Oncelik: Manuel Komut
        command_sub_ = this->create_subscription<std_msgs::msg::Int32>(
            "/command/angle", 10,
            std::bind(&MuxNode::command_callback, this, std::placeholders::_1));

        // 2. Oncelik: Pure Pursuit (GPS+IMU)
        pure_pursuit_sub_ = this->create_subscription<std_msgs::msg::Int32>(
            "/pure_pursuit/angle", 10,
            std::bind(&MuxNode::pure_pursuit_callback, this, std::placeholders::_1));

        // 3. Oncelik: Serit Takibi (Kamera)
        lane_sub_ = this->create_subscription<std_msgs::msg::Int32>(
            "/lane/angle", 10,
            std::bind(&MuxNode::lane_callback, this, std::placeholders::_1));

        // Nihai Cikis: Araca giden asil direksiyon komutu
        final_pub_ = this->create_publisher<std_msgs::msg::Int32>(
            "/steering_angle_topic", 10);

        override_pub_ = this->create_publisher<std_msgs::msg::Bool>(
            "/mux/override_active", 10);

        timer_ = this->create_wall_timer(
            100ms, std::bind(&MuxNode::timer_callback, this));

        RCLCPP_INFO(this->get_logger(),
            "Mux Node baslatildi (Cmd Timeout: %.2f sn, PP Timeout: %.2f sn)",
            command_timeout_, pure_pursuit_timeout_);
    }

private:
    rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr command_sub_;
    rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr pure_pursuit_sub_;
    rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr lane_sub_;

    rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr final_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr override_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    std::optional<std_msgs::msg::Int32> last_command_msg_;
    std::optional<std_msgs::msg::Int32> last_pure_pursuit_msg_;
    std::optional<std_msgs::msg::Int32> last_lane_msg_;

    std::optional<rclcpp::Time> last_command_time_;
    std::optional<rclcpp::Time> last_pure_pursuit_time_;

    double command_timeout_;
    double pure_pursuit_timeout_;

    void command_callback(const std_msgs::msg::Int32::SharedPtr msg) {
        last_command_msg_ = *msg;
        last_command_time_ = this->now();
    }

    void pure_pursuit_callback(const std_msgs::msg::Int32::SharedPtr msg) {
        last_pure_pursuit_msg_ = *msg;
        last_pure_pursuit_time_ = this->now();
    }

    void lane_callback(const std_msgs::msg::Int32::SharedPtr msg) {
        last_lane_msg_ = *msg;
    }

    void timer_callback() {
        bool command_active = false;
        bool pure_pursuit_active = false;
        auto current_time = this->now();

        // Command Timeout Kontrolu
        if (last_command_time_.has_value()) {
            double elapsed = (current_time - last_command_time_.value()).seconds();
            if (elapsed < command_timeout_)
                command_active = true;
            else
                last_command_time_.reset();
        }

        // Pure Pursuit Timeout Kontrolu
        if (last_pure_pursuit_time_.has_value()) {
            double elapsed = (current_time - last_pure_pursuit_time_.value()).seconds();
            if (elapsed < pure_pursuit_timeout_)
                pure_pursuit_active = true;
            else
                last_pure_pursuit_time_.reset();
        }

        // --- HIYERARSI KARAR MEKANIZMASI ---

        if (command_active && last_command_msg_.has_value()) {
            // 1. En yuksek oncelik: Command
            final_pub_->publish(last_command_msg_.value());
            publish_override(true);
            RCLCPP_DEBUG(this->get_logger(), "MUX: COMMAND aktif -> %d", last_command_msg_.value().data);
        }
        else if (pure_pursuit_active && last_pure_pursuit_msg_.has_value()) {
            // 2. Ikinci oncelik: Pure Pursuit
            final_pub_->publish(last_pure_pursuit_msg_.value());
            publish_override(false);
            RCLCPP_DEBUG(this->get_logger(), "MUX: PURE PURSUIT aktif -> %d", last_pure_pursuit_msg_.value().data);
        }
        else {
            // 3. Ucuncu oncelik: Lane Follower (Kamera)
            if (last_lane_msg_.has_value()) {
                final_pub_->publish(last_lane_msg_.value());
                RCLCPP_DEBUG(this->get_logger(), "MUX: LANE aktif -> %d", last_lane_msg_.value().data);
            }
            publish_override(false);
        }
    }

    void publish_override(bool active) {
        auto msg = std_msgs::msg::Bool();
        msg.data = active;
        override_pub_->publish(msg);
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MuxNode>());
    rclcpp::shutdown();
    return 0;
}
