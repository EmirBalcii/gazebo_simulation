cmake_minimum_required(VERSION 3.8)
project(robotaksi_sim)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ignition-gazebo6 REQUIRED)
find_package(ignition-plugin1 REQUIRED COMPONENTS register)
find_package(ignition-transport11 REQUIRED)
find_package(ignition-msgs8 REQUIRED)

# --- Gazebo eklentisi: trafik isigi kontrolcusu ---
add_library(robotaksi_traffic_light SHARED src/traffic_light.cpp)
target_compile_features(robotaksi_traffic_light PRIVATE cxx_std_17)
target_link_libraries(robotaksi_traffic_light
  ignition-gazebo6::ignition-gazebo6
  ignition-plugin1::register
  ignition-transport11::ignition-transport11
  ignition-msgs8::ignition-msgs8
)
install(TARGETS robotaksi_traffic_light LIBRARY DESTINATION lib)

install(PROGRAMS scripts/kamera_aci_ayar.py DESTINATION lib/${PROJECT_NAME})

install(
  DIRECTORY launch models worlds config urdf meshes
  DESTINATION share/${PROJECT_NAME}
)

# Paketi source edince Gazebo model:// yollarini ve eklentileri bulsun
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/${PROJECT_NAME}.dsv.in")

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
