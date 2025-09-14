# 2D FFT Image Reconstructor (Flet Version)

## 概要 (Overview)

このアプリケーションは、画像を 2D 高速フーリエ変換（FFT）し、その周波数成分を低周波から順に適用していくことで、画像が再構成されていく過程を視覚的に観察するためのツールです。FFT や画像処理の学習・教育目的で作成しました。
このバージョンは、GUI フレームワークとして Flet を使用しています。

This application is a tool for visualizing the process of image reconstruction from its 2D Fast Fourier Transform (FFT) components. It allows users to observe how an image is formed by incrementally adding frequency components, starting from the lowest frequencies. This project was created for educational purposes in the fields of FFT and image processing.
This version of the application is built using the Flet framework for the graphical user interface.

## ✨ デモ (Demo)

![FFT_Reconstruction_Flet_demo](/assets/FFT_Reconstruction_Flet_demo.gif)

## 🚀 特徴 (Features)

- **インタラクティブな画像再構成**: 追加する周波数成分の量（枚数またはパーセンテージ）を設定し、再構成プロセスを制御できます。
- **サンプル画像の搭載**: `scikit-image`ライブラリに含まれる複数の標準的な画像をドロップダウンから簡単に選択できます。
- **プロセスの可視化**: 元画像と再構成中の画像を並べて表示し、リアルタイムで変化を確認できます。
- **中断・リセット機能**: 再構成プロセスをいつでも中断・リセットできます。

---

- **Interactive Image Reconstruction**: Control the reconstruction process by setting the number or percentage of frequency components to add.
- **Sample Images**: Choose from a selection of standard images from the scikit-image library.
- **Process Visualization**: View the original and reconstructed images side-by-side in real-time.
- **Stop and Reset**: Interrupt or reset the reconstruction process at any time.

## 🛠️ 動作環境 (Requirements)

- Python 3.8+
- flet
- numpy
- scipy
- scikit-image
- pillow

## 📦 セットアップと使い方 (Setup and Usage)

1.  **リポジトリをクローンします:**

    ```bash
    git clone [https://github.com/AngyoKosaka/image-fft-reconstruction-flet.git](https://github.com/AngyoKosaka/image-fft-reconstruction-flet.git)
    cd image-fft-reconstruction-flet
    ```

2.  **必要なライブラリをインストールします:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **アプリケーションを起動します:**
    ```bash
    python flet_fft_app.py
    ```
