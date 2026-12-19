#!/usr/bin/env python3
"""Tabela YOLO egitimi - YATAY AYNALAMA (fliplr) KAPALI.

Sol/sag levhalar birbirinin aynasi oldugu icin aynalama augmentasyonu 'soladon' ile 'sagadon'u
karistirir. Burada fliplr=0 (ve flipud=0) sabit.

Kullanim:
  python3 egit_tabela.py --data /yol/data.yaml
  python3 egit_tabela.py --data /yol/data.yaml --weights epoch34.pt --epochs 100 --device 0
Sonuc: runs/detect/<ad>/weights/best.pt  (ONNX icin: yolo export model=best.pt format=onnx)
"""
import argparse

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True, help='data.yaml (train/val yollari bu makinedeki gercek klasorler olmali)')
ap.add_argument('--weights', default='yolov8s.pt', help='baslangic agirligi (epoch34.pt ile devam edilebilir)')
ap.add_argument('--epochs', type=int, default=100)
ap.add_argument('--imgsz', type=int, default=640)
ap.add_argument('--device', default='0', help="GPU icin '0', CPU icin 'cpu'")
ap.add_argument('--name', default='tabela_aynasiz')
a = ap.parse_args()

YOLO(a.weights).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, device=a.device, name=a.name,
                      fliplr=0.0, flipud=0.0)
