// Trafik isigi kontrol dugumu (gercek aractaki tabela paketinden, degistirilmedi).
// /confirmed_sign: kirmizi_isik -> brake_on, yesil_isik -> speed_on (sim_arac_arayuzu_node servisleri).
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <string>

class IsikKontrolNode : public rclcpp::Node {
public:
    IsikKontrolNode() : Node("isik_kontrol_node") {

        confirmed_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/confirmed_sign", 10,
            std::bind(&IsikKontrolNode::confirmedCallback, this, std::placeholders::_1));

        brake_client_ = this->create_client<std_srvs::srv::Trigger>("brake_on");
        speed_client_ = this->create_client<std_srvs::srv::Trigger>("speed_on");

        RCLCPP_INFO(this->get_logger(), "Isik Kontrol Node baslatildi");
    }

private:
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr confirmed_sub_;
    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr brake_client_;
    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr speed_client_;

    void confirmedCallback(const std_msgs::msg::String::SharedPtr msg) {
        if (msg->data == "kirmizi_isik") {
            callService(brake_client_, "brake_on");
        } else if (msg->data == "yesil_isik") {
            callService(speed_client_, "speed_on");
        }
    }

    void callService(rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr &client,
                      const std::string &name) {
        if (!client->service_is_ready()) {
            RCLCPP_WARN(this->get_logger(), "%s servisi hazir degil", name.c_str());
            return;
        }

        auto request = std::make_shared<std_srvs::srv::Trigger::Request>();

        client->async_send_request(
            request,
            [this, name](rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture future) {
                auto response = future.get();
                if (response->success) {
                    RCLCPP_INFO(this->get_logger(), "%s basarili: %s",
                                name.c_str(), response->message.c_str());
                } else {
                    RCLCPP_WARN(this->get_logger(), "%s basarisiz: %s",
                                name.c_str(), response->message.c_str());
                }
            });
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<IsikKontrolNode>());
    rclcpp::shutdown();
    return 0;
}
