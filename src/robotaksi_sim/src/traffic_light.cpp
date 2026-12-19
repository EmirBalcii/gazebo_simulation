// Robotaksi trafik isigi kontrolcusu (Ignition Gazebo Fortress system plugin)
//
// Modelin (ic ice modeller dahil) icindeki "red_on", "yellow_on", "green_on"
// adli gorselleri simulasyon zamanina gore one cikarir (yanik) ya da sinyal
// kafasinin icine saklar (sonuk). Malzeme degistirmek yerine poz degistirilir;
// cunku Fortress'ta kamera sensorleri calisma anindaki malzeme degisikligini
// gormez, poz degisikligini gorur.
//
// Faz sirasi (Turkiye): KIRMIZI -> KIRMIZI_SARI -> YESIL -> SARI -> ...
//
// SDF parametreleri (hepsi opsiyonel):
//   <red_time>12</red_time>
//   <red_yellow_time>2</red_yellow_time>
//   <green_time>12</green_time>
//   <yellow_time>3</yellow_time>
//   <offset>0</offset>             dongu baslangic kaydirmasi [s]
//   <hide_offset>0 0.12 0</hide_offset>  sonukken gorselin kaydirilacagi miktar
//                                        (gorselin ebeveyn link cercevesinde)
//   <topic>/traffic_lights/NAME</topic>  durum yayini (ignition.msgs.StringMsg)

#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <ignition/gazebo/System.hh>
#include <ignition/gazebo/Model.hh>
#include <ignition/gazebo/Util.hh>
#include <ignition/gazebo/components/Name.hh>
#include <ignition/gazebo/components/Pose.hh>
#include <ignition/gazebo/components/Visual.hh>
#include <ignition/math/Pose3.hh>
#include <ignition/msgs/stringmsg.pb.h>
#include <ignition/plugin/Register.hh>
#include <ignition/transport/Node.hh>
#include <ignition/common/Console.hh>

namespace robotaksi_sim
{

class TrafficLight : public ignition::gazebo::System,
                     public ignition::gazebo::ISystemConfigure,
                     public ignition::gazebo::ISystemPreUpdate
{
  enum Phase { RED = 0, RED_YELLOW, GREEN, YELLOW };

  struct Lamp
  {
    ignition::gazebo::Entity entity;
    ignition::math::Pose3d onPose;
    int color;  // 0 kirmizi, 1 sari, 2 yesil
  };

public:
  void Configure(const ignition::gazebo::Entity & _entity,
                 const std::shared_ptr<const sdf::Element> & _sdf,
                 ignition::gazebo::EntityComponentManager & _ecm,
                 ignition::gazebo::EventManager &) override
  {
    this->model = _entity;
    ignition::gazebo::Model m(_entity);
    this->name = m.Name(_ecm);

    auto get = [&](const char * key, double def) {
        return _sdf->HasElement(key) ? _sdf->Get<double>(key) : def;
      };
    this->durations[RED] = get("red_time", 12.0);
    this->durations[RED_YELLOW] = get("red_yellow_time", 2.0);
    this->durations[GREEN] = get("green_time", 12.0);
    this->durations[YELLOW] = get("yellow_time", 3.0);
    this->offset = get("offset", 0.0);
    if (_sdf->HasElement("hide_offset")) {
      this->hideOffset = _sdf->Get<ignition::math::Vector3d>("hide_offset");
    }

    std::string topic = _sdf->HasElement("topic") ?
      _sdf->Get<std::string>("topic") : "/traffic_lights/" + this->name;
    this->pub = this->node.Advertise<ignition::msgs::StringMsg>(topic);

    ignmsg << "[TrafficLight] " << this->name << ": kirmizi " << this->durations[RED]
           << " s, kirmizi+sari " << this->durations[RED_YELLOW]
           << " s, yesil " << this->durations[GREEN]
           << " s, sari " << this->durations[YELLOW]
           << " s, offset " << this->offset << " s, topic " << topic << std::endl;
  }

  void PreUpdate(const ignition::gazebo::UpdateInfo & _info,
                 ignition::gazebo::EntityComponentManager & _ecm) override
  {
    if (!this->initialized) {
      this->FindLamps(_ecm);
      if (this->lamps.empty()) {
        return;
      }
      this->initialized = true;
    }

    const double t = std::chrono::duration<double>(_info.simTime).count();
    const double cycle = this->durations[0] + this->durations[1] +
      this->durations[2] + this->durations[3];
    double tc = std::fmod(t + this->offset, cycle);
    if (tc < 0) {tc += cycle;}

    int phase = RED;
    for (int i = 0; i < 4; ++i) {
      if (tc < this->durations[i]) {phase = i; break;}
      tc -= this->durations[i];
    }

    if (phase != this->current) {
      this->current = phase;
      this->Apply(_ecm);
      this->Publish();
      this->lastPub = t;
    } else if (t - this->lastPub >= 1.0) {
      // Sonradan baglananlar icin periyodik yayin
      this->Publish();
      this->lastPub = t;
    }
  }

private:
  void FindLamps(ignition::gazebo::EntityComponentManager & _ecm)
  {
    for (auto e : _ecm.Descendants(this->model)) {
      if (!_ecm.Component<ignition::gazebo::components::Visual>(e)) {continue;}
      auto n = _ecm.Component<ignition::gazebo::components::Name>(e);
      auto p = _ecm.Component<ignition::gazebo::components::Pose>(e);
      if (!n || !p) {continue;}
      int color = -1;
      if (n->Data() == "red_on") {color = 0;}
      else if (n->Data() == "yellow_on") {color = 1;}
      else if (n->Data() == "green_on") {color = 2;}
      if (color < 0) {continue;}
      this->lamps.push_back({e, p->Data(), color});
    }
    if (!this->lamps.empty()) {
      ignmsg << "[TrafficLight] " << this->name << ": " << this->lamps.size()
             << " lamba bulundu" << std::endl;
    }
  }

  void Apply(ignition::gazebo::EntityComponentManager & _ecm)
  {
    const bool on[4][3] = {
      {true, false, false},   // RED
      {true, true, false},    // RED_YELLOW
      {false, false, true},   // GREEN
      {false, true, false},   // YELLOW
    };
    for (const auto & l : this->lamps) {
      ignition::math::Pose3d pose = l.onPose;
      if (!on[this->current][l.color]) {
        pose.Pos() += this->hideOffset;
      }
      auto comp = _ecm.Component<ignition::gazebo::components::Pose>(l.entity);
      if (comp) {
        comp->Data() = pose;
        _ecm.SetChanged(l.entity, ignition::gazebo::components::Pose::typeId,
          ignition::gazebo::ComponentState::OneTimeChange);
      }
    }
  }

  void Publish()
  {
    static const char * names[4] = {"RED", "RED_YELLOW", "GREEN", "YELLOW"};
    ignition::msgs::StringMsg msg;
    msg.set_data(names[this->current]);
    this->pub.Publish(msg);
  }

  ignition::gazebo::Entity model{ignition::gazebo::kNullEntity};
  std::string name;
  double durations[4]{12.0, 2.0, 12.0, 3.0};
  double offset{0.0};
  ignition::math::Vector3d hideOffset{0.0, 0.12, 0.0};
  std::vector<Lamp> lamps;
  bool initialized{false};
  int current{-1};
  double lastPub{-1e9};
  ignition::transport::Node node;
  ignition::transport::Node::Publisher pub;
};

}  // namespace robotaksi_sim

IGNITION_ADD_PLUGIN(robotaksi_sim::TrafficLight,
                    ignition::gazebo::System,
                    robotaksi_sim::TrafficLight::ISystemConfigure,
                    robotaksi_sim::TrafficLight::ISystemPreUpdate)
