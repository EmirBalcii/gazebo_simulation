// Tabela filtre dugumu (gercek aractaki tabela paketinden, degistirilmedi).
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <deque>
#include <map>
#include <string>
#include <mutex>

class FiltreNode : public rclcpp::Node {
public:
    FiltreNode() : Node("filtre_node") {

        tabela_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/traffic_sign", 10,
            std::bind(&FiltreNode::tabelaCallback, this, std::placeholders::_1));

        confirmed_pub_ = this->create_publisher<std_msgs::msg::String>(
            "/confirmed_sign", 10);

        // ★ YENİ: GorevNode'dan reset sinyali dinle
        reset_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/gorev_tamamlandi", 10,
            std::bind(&FiltreNode::resetCallback, this, std::placeholders::_1));

        RCLCPP_INFO(this->get_logger(), "Filtre Node baslatildi");
    }

private:
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr tabela_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr confirmed_pub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr reset_sub_; // ★ YENİ
    std::mutex mutex_;

    const int   BUFFER_SIZE   = 10;
    const float ESIK          = 0.7f;
    const float MAX_MESAFE_M  = 5.0f;
    const float MIN_MESAFE_M  = 0.3f;

    std::deque<std::string> buffer_;
    std::string son_onaylanan_ = "";

    // -------------------------------------------------------
    // ★ YENİ: Reset callback
    // -------------------------------------------------------
    void resetCallback(const std_msgs::msg::String::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (son_onaylanan_ == msg->data) {
            son_onaylanan_ = "";
            buffer_.clear();
            RCLCPP_INFO(this->get_logger(),
                "Reset alindi: '%s' tekrar tetiklenebilir", msg->data.c_str());
        }
    }

    // -------------------------------------------------------
    // Tabela callback
    // -------------------------------------------------------
    void tabelaCallback(const std_msgs::msg::String::SharedPtr msg) {
        std::string data = msg->data;

        std::string tabela_adi;
        float mesafe_m   = 0.0f;
        float confidence = 0.0f;

        size_t p1 = data.find(',');
        size_t p2 = data.find(',', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) return;

        tabela_adi = data.substr(0, p1);
        try {
            mesafe_m   = std::stof(data.substr(p1 + 1, p2 - p1 - 1));
            confidence = std::stof(data.substr(p2 + 1));
        } catch (...) { return; }

        if (mesafe_m > MAX_MESAFE_M || mesafe_m < MIN_MESAFE_M) return;
        if (confidence < 0.6f) return;

        std::lock_guard<std::mutex> lock(mutex_);

        if ((int)buffer_.size() >= BUFFER_SIZE)
            buffer_.pop_front();
        buffer_.push_back(tabela_adi);

        std::string onaylanan = confirmationKontrol();
        if (onaylanan.empty()) return;

        if (onaylanan == son_onaylanan_) return;

        son_onaylanan_ = onaylanan;
        buffer_.clear();

        auto out = std_msgs::msg::String();
        out.data = onaylanan;
        confirmed_pub_->publish(out);

        RCLCPP_INFO(this->get_logger(), "Onaylandi: %s", onaylanan.c_str());
    }

    std::string confirmationKontrol() {
        if ((int)buffer_.size() < BUFFER_SIZE) return "";

        std::map<std::string, int> sayac;
        for (auto& t : buffer_) sayac[t]++;

        for (auto& [tabela, sayi] : sayac) {
            if ((float)sayi / BUFFER_SIZE >= ESIK)
                return tabela;
        }
        return "";
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<FiltreNode>());
    rclcpp::shutdown();
    return 0;
}