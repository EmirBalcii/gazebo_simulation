# 🚕 Robotaksi Otonom Sürüş & Simülasyon Sistemi

Bu depo, ROS 2 tabanlı otonom robotaksi sürüş yazılımını (`robotaksi_otonom`) ve özel parkur/araç simülasyon ortamını (`robotaksi_sim`) içerir.

## 📁 Proje Yapısı

```text
src/
├── robotaksi_otonom/        # Otonom sürüş, algılama, karar ve kontrol düğümleri
│   ├── config/              # Şerit takip ve simülasyon parametreleri (serit_sim.yaml)
│   ├── launch/              # Otonom sürüş başlatma dosyaları
│   ├── scripts/             # Python tabanlı rota, waypoint ve tabela düğümleri
│   ├── src/                 # C++ tabanlı algılama, filtreleme, mux ve araç arayüzü düğümleri
│   └── tools/               # Tabela modeli eğitim aracı (egit_tabela.py)
│
└── robotaksi_sim/           # Gazebo/SDF parkur ve araç simülasyon paketi
    ├── config/              # RViz, CycloneDDS, yol ağı (JSON) ve waypoint (CSV) dosyaları
    ├── launch/              # Simülasyon başlatma dosyası (sim.launch.py)
    ├── meshes/              # Araç gövdesi, tekerlekler, LiDAR ve ZED 2 STL modelleri
    ├── models/              # Parkur, tünel, trafik ışıkları, dubalar ve trafik tabelaları
    ├── scripts/             # Kamera açı ayar aracı (kamera_aci_ayar.py)
    ├── src/                 # Dinamik trafik ışığı eklentisi (traffic_light.cpp)
    ├── tools/               # Parkur dokusu, bariyer, waypoint ve mesh dönüştürme araçları
    ├── urdf/                # Araç ve ZED 2 stereo kamera Xacro tanımları
    └── worlds/              # Simülasyon dünyası (robotaksi_parkur.sdf)
```

---

## 🧩 Paketler ve Düğümler (Nodes)

### 1. `robotaksi_otonom`
Otonom sürüş pipeline'ını yöneten ana yazılım paketidir.

* **Algılama (Perception):**
  * `lane_following_node` (C++): Kamera verisi üzerinden şerit takibi yapar.
  * `lidar_engel_node` (C++): LiDAR verileriyle engel tespiti ve kaçınma hesaplamaları yürütür.
  * `tabela_node` (C++) / `sim_tabela_node.py` (Python): Trafik tabelalarını algılar.
  * `isik_kontrol_node` (C++): Trafik ışığı durumlarını işler.
* **Planlama (Planning):**
  * `rota_planlayici_node.py` (Python): Yol ağı üzerinde rota planlaması yapar.
  * `waypoint_takip_node.py` (Python): Belirlenen hedefler (waypoints) boyunca sürüş rehberliği sağlar.
* **Karar ve Kontrol (Decision & Control):**
  * `mux_node` (C++): Farklı modüllerden gelen sürüş komutlarını önceliklendirerek birleştirir.
  * `filtre_node` (C++): Kontrol/sensör verilerini yumuşatır ve filtreler.
  * `sim_arac_arayuzu_node` (C++): Hesaplanan sürüş komutlarını simülasyon aracına aktarır.

### 2. `robotaksi_sim`
Aracın ve yarışma parkurunun sanal ortamda test edilmesini sağlar.

* **Araç & Sensör Modelleri:** `robotaksi.urdf.xacro` ve `zed2.urdf.xacro` ile gövde, tekerlek, LiDAR ve ZED 2 stereo kamera tanımları.
* **Parkur & Modeller:** `robotaksi_parkur.sdf` dünyası içerisinde tünel, yaya geçidi, durak, kırmızı/beyaz dubalar, trafik ışıkları (`trafik_isigi_1`, `trafik_isigi_2`) ve yön/uyarı tabelaları (`soladon`, `sagadon`, `zileri`, `yayagecidi`).
* **Yardımcı Araçlar:** `tools/` altında parkur dokusu, bariyer ve waypoint üretici Python betikleri.

---

## ⚙️ Gereksinimler

* **İşletim Sistemi:** Ubuntu 22.04 LTS
* **ROS 2 Sürümü:** ROS 2 Humble Hawksbill
* **Simülasyon:** Gazebo (SDF / URDF / Xacro desteği)
* **DDS:** CycloneDDS (`cyclonedds_sim.xml` yapılandırması dahil)
* **Derleme Aracı:** `colcon`

---

## 🚀 Kurulum ve Derleme

1. Bir ROS 2 çalışma alanı oluşturun ve depoyu `src` klasörüne klonlayın:
   ```bash
   mkdir -p ~/robotaksi_ws/src
   cd ~/robotaksi_ws/src
   git clone <REPO_LINKI> .
   ```

2. Bağımlılıkları yükleyin:
   ```bash
   cd ~/robotaksi_ws
   rosdep install --from-paths src --ignore-src -r -y
   ```

3. Paketleri derleyin:
   ```bash
   colcon build --symlink-install
   source install/setup.bash
   ```

---

## ▶️ Çalıştırma

### 1. Simülasyon Ortamını Başlatma
İlk terminalde parkur ve araç simülasyonunu başlatın:
```bash
source ~/robotaksi_ws/install/setup.bash
ros2 launch robotaksi_sim sim.launch.py
```

### 2. Otonom Sürüşü Başlatma
İkinci terminalde tüm otonom sürüş düğümlerini başlatın:
```bash
source ~/robotaksi_ws/install/setup.bash
ros2 launch robotaksi_otonom otonom_sim.launch.py
```

*Yalnızca şerit takip modülünü test etmek için:*
```bash
ros2 launch robotaksi_otonom serit_takip_sim.launch.py
```

---

## 🛠️ Yardımcı Araçlar

* **Tabela Eğitimi:** `robotaksi_otonom/tools/egit_tabela.py`
* **Kamera Açı Ayarı:** `robotaksi_sim/scripts/kamera_aci_ayar.py`
* **Parkur & Waypoint Üretimi:** `robotaksi_sim/tools/` altındaki `generate_waypoints.py`, `generate_barriers.py` ve `generate_parkur_texture.py`