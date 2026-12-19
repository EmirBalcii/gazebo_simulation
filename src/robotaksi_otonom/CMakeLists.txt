cmake_minimum_required(VERSION 3.8)
project(robotaksi_otonom)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(ament_index_cpp REQUIRED)

# onnxruntime (gercek aractaki tabela paketiyle ayni yer)
set(ONNXRUNTIME_DIR /opt/onnxruntime CACHE PATH "onnxruntime kurulum klasoru")

add_executable(lane_following_node src/lane_following_node.cpp)
ament_target_dependencies(lane_following_node rclcpp sensor_msgs std_msgs cv_bridge)
target_link_libraries(lane_following_node ${OpenCV_LIBS})

add_executable(mux_node src/mux_node.cpp)
ament_target_dependencies(mux_node rclcpp std_msgs)

# Gercek aractaki serial_comm_node'un simulasyon karsiligi
add_executable(sim_arac_arayuzu_node src/sim_arac_arayuzu_node.cpp)
ament_target_dependencies(sim_arac_arayuzu_node rclcpp std_msgs std_srvs geometry_msgs)

# Tabela algilama (YOLO, onnxruntime) ve filtre - gercek aractaki tabela paketinden
add_executable(tabela_node src/tabela_node.cpp)
ament_target_dependencies(tabela_node rclcpp sensor_msgs std_msgs cv_bridge ament_index_cpp)
target_include_directories(tabela_node PRIVATE ${ONNXRUNTIME_DIR}/include)
target_link_directories(tabela_node PRIVATE ${ONNXRUNTIME_DIR}/lib)
target_link_libraries(tabela_node ${OpenCV_LIBS} onnxruntime)
# LD_LIBRARY_PATH ayarli olmasa da libonnxruntime bulunsun
set_target_properties(tabela_node PROPERTIES
  BUILD_RPATH ${ONNXRUNTIME_DIR}/lib INSTALL_RPATH ${ONNXRUNTIME_DIR}/lib)

# Lidar ile engel tespiti + anlik rota ile kacis (/command/angle)
add_executable(lidar_engel_node src/lidar_engel_node.cpp)
ament_target_dependencies(lidar_engel_node rclcpp sensor_msgs nav_msgs geometry_msgs std_msgs std_srvs)

add_executable(filtre_node src/filtre_node.cpp)
ament_target_dependencies(filtre_node rclcpp std_msgs)

# Trafik isigi: kirmizi -> brake_on, yesil -> speed_on
add_executable(isik_kontrol_node src/isik_kontrol_node.cpp)
ament_target_dependencies(isik_kontrol_node rclcpp std_msgs std_srvs)

install(TARGETS lane_following_node mux_node sim_arac_arayuzu_node tabela_node filtre_node lidar_engel_node isik_kontrol_node
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config model DESTINATION share/${PROJECT_NAME})

# Python dugumleri: rota planlayici, waypoint takip (pure pursuit), simulasyon tabela kaynagi
install(PROGRAMS
  scripts/rota_planlayici_node.py
  scripts/waypoint_takip_node.py
  scripts/sim_tabela_node.py
  DESTINATION lib/${PROJECT_NAME})

ament_package()
