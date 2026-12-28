/**
 * Bilingual EN / 日本語 strings for the CTKernelConversion interactive web demo.
 * Restrained academic tone.
 */

export const TRANSLATIONS = {
  en: {
    pageTitle: "CTKernelConversion — Sharp-to-Soft CT Kernel Demo",
    brandSub: "Tanabe, Kaji et al. (2022) · Frontiers in Artificial Intelligence",
    repoLink: "GitHub Repository",
    paperLink: "Paper (DOI)",
    heroTitle: "CT Kernel Conversion: Spatial & Frequency-Domain Demonstration",
    heroLead:
      "Interactive inspection of sharp-kernel edge overshoot, correlated quantum noise, soft-kernel smoothing, and frequency-matched conversion on a deterministic synthetic 2D chest CT phantom in Hounsfield Units (HU).",
    heroNote:
      "Note: This browser demonstration executes exact client-side radix-2 2D FFT filtering (linear Wiener / frequency-matched conversion) for pedagogy and spectral inspection. In the companion Python package (ct_kernel_conversion), paired full-range and partial-range UNet-ResNet generators perform non-linear, spatially adaptive sharp-to-soft DICOM translation.",

    // Viewer card
    viewerHeading: "Comparison Viewer",
    viewCurtain: "Curtain Split",
    viewSide: "Side-by-Side",
    viewDiff: "|Sharp − Output|",
    labelSharpInput: "Sharp Input",
    labelOutputWiener: "Wiener Converted",
    labelOutputSoft: "Ideal Soft Ref.",
    labelOutputPhantom: "True Phantom",
    labelDiffMap: "Absolute Difference",
    labelCurtainHint: "Drag divider to compare · Click/drag image to move profile line",
    labelExternalLoaded: "Local image loaded (processed in browser, never uploaded)",
    resetPhantom: "Reset Synthetic Phantom",
    dropTitle: "Load Local Slice Image (Optional)",
    dropDesc: "Drop PNG, JPEG, or WebP here, or click to select. Center-cropped and resampled to 256×256 locally in your browser; nothing is transmitted.",
    dropInvalid: "Unsupported file type. Please choose a PNG, JPEG, or WebP image.",

    // Targets & window presets
    targetLabel: "Right Panel / Output",
    targetWiener: "Wiener Matched",
    targetSoft: "Soft Reference",
    targetPhantom: "True Phantom",
    windowLabel: "Display Window (W / L)",
    windowLung: "Lung (1500 / −600)",
    windowMed: "Mediastinum (400 / 40)",
    windowFull: "Full (2600 / 200)",
    windowGray: "Auto (0–255)",

    // Sliders
    controlsHeading: "Kernel & Filter Parameters",
    sharpGainLabel: "Sharp-Kernel Edge Gain",
    noiseLevelLabel: "Quantum Noise (HU RMS @ gain 1.15)",
    sigmaSoftLabel: "Target Soft Bandwidth σ",
    lambdaLabel: "Wiener Regularization λ",
    cyclesPerPx: "cycles/px",

    // Metrics
    metricsHeading: "Quantitative Agreement (vs. Soft Reference)",
    metricsHeadingExternal: "Difference Relative to Input Slice",
    metricsExternalNote: "No ground-truth soft reference is available for a user-supplied image; the sharp-kernel response H_sharp(r) is assumed from the slider above (not estimated), and the table reports difference relative to the resampled input slice.",
    metricsLambdaNote: "Same-noise soft ref. shares the noise realization with Sharp (so λ = 0 matches it exactly); noise-free soft target H_soft·P reveals the bias–variance minimum at nonzero λ.",
    tableComparison: "Comparison",
    metricSharpVsSoft: "Sharp vs. Soft Ref.",
    metricConvVsSoft: "Wiener vs. Soft Ref.",
    metricConvVsClean: "Wiener vs. Clean Soft",
    metricSharpVsInput: "Input vs. Filtered",
    metricMaeAll: "MAE (All)",
    metricMaeMid: "MAE [−200, 200] HU",
    metricRmse: "RMSE",
    metricMaxAbs: "Max |Δ|",
    metricDiffScale: "Diff Scale",

    // Line profile
    profileHeading: "1D Line Profile",
    orientH: "Horizontal",
    orientV: "Vertical",
    landmarkRib: "Rib Cortex",
    landmarkBronchus: "Bronchial Wall",
    landmarkVessel: "Pulmonary Vessel",
    landmarkGgo: "GGO Patch",
    profilePos: "Line Position",
    profileAxisX: "Position (pixels)",
    profileAxisY: "Intensity (HU)",
    profileAxisYPseudo: "Pseudo-HU",
    profileOvershoot: "Max Edge Δ (Sharp − Soft)",
    profileOvershootExt: "Max Edge Δ (Input − Filtered)",
    profilePeakSharp: "Sharp Peak",
    profilePeakSoft: "Soft Peak",
    profilePeakFiltered: "Filtered Peak",
    legendSharp: "Sharp Input",
    legendWiener: "Wiener Converted",
    legendSoft: "Soft Reference",
    legendPhantom: "True Phantom",
    legendEff: "Effective H_eff",

    // Spectrum & MTF
    spectrumHeading: "Radial 2D FFT Power Spectrum & MTF",
    specTabPsd: "Power Spectrum (PSD)",
    specTabMtf: "Transfer Functions (MTF)",
    specAxisX: "Spatial Frequency (cycles / pixel)",
    specAxisYPsd: "Azimuthal PSD",
    specAxisYMtf: "Gain |H(r)|",
    specHannLabel: "2D Hann Window",
    specNote:
      "Mid-high frequencies (0.15–0.40 cycles/px) separate edge enhancement and amplified ramp quantum noise from the low-pass soft-kernel attenuation.",
    mtfNote:
      "H_sharp(r) boosts mid-high frequencies (causing edge overshoot); H_soft(r) attenuates them. The known-kernel Wiener filter W(r) matches H_eff(r) = H_sharp(r)W(r) to H_soft(r) with quadratic frequency regularization λ(r).",

    // Fusion curve
    fusionHeading: "Deep-Model HU-Range Fusion (ct_kernel_conversion/fusion.py)",
    fusionDesc:
      "In the Python package, two UNet-ResNet generators are combined by smooth linear ramps on the partial-model intensity: the partial model ([−300, 300] HU) dominates soft tissue and airway walls in [−200, 200] HU, while the full model ([−2048, 4000] HU) dominates lung parenchyma, air, and bone. Outside-FOV pixels (−2048 HU) are preserved verbatim.",
    fusionFullLabel: "w_full (Full-Range Model)",
    fusionPartLabel: "w_partial (Partial-Range Model)",

    // Method & benchmark
    methodHeading: "Model & Phantom Benchmark Context",
    benchCaption: "Package benchmark (README.md) on 4 Aquilion PRIME phantom DICOM slices (FC51 sharp → FC13 soft):",
    benchSlice: "Slice",
    benchSharpMae: "Sharp MAE (All / [−200, 200] HU)",
    benchConvMae: "Converted Fused MAE (All / [−200, 200] HU)",
    disclaimerSynthetic:
      "The canvas above uses only a synthetic mathematical phantom (elliptical thorax, ribs, spine, lungs, pulmonary vessels, bronchial walls, and ground-glass patch). No patient or clinical DICOM images are bundled in docs/.",
    footerText:
      "MIT License · Source code and pretrained PyTorch weights at github.com/shizuo-kaji/CTKernelConversion",
  },
  ja: {
    pageTitle: "CTKernelConversion — CT再構成カーネル変換デモ",
    brandSub: "Tanabe, Kaji et al. (2022) · Frontiers in Artificial Intelligence",
    repoLink: "GitHub リポジトリ",
    paperLink: "論文 (DOI)",
    heroTitle: "CTカーネル変換：空間・周波数領域インタラクティブデモ",
    heroLead:
      "決定論的な合成2次元胸部CTファントム（HU値）を用いて、シャープカーネルによるエッジオーバーシュート（リンギング）・相関量子ノイズ、ソフトカーネルの平滑化、および周波数整合（Wiener）フィルタの挙動をリアルタイムに可視化します。",
    heroNote:
      "注：本ブラウザデモでは教育・周波数解析を目的として、クライアントサイドの正確な基数2・2次元FFT（線形Wiener／周波数整合変換）を実行しています。Pythonパッケージ本体（ct_kernel_conversion）では、full / partial の2系統のUNet-ResNet生成器により非線形・空間適応的なシャープ→ソフトDICOM変換を行います。",

    viewerHeading: "比較ビューア",
    viewCurtain: "カーテン比較",
    viewSide: "並列表示",
    viewDiff: "差分 |Sharp − Output|",
    labelSharpInput: "シャープ入力",
    labelOutputWiener: "Wiener 変換",
    labelOutputSoft: "理想ソフト参照",
    labelOutputPhantom: "真のファントム",
    labelDiffMap: "絶対差分マップ",
    labelCurtainHint: "境界線をドラッグして比較・画像上のクリック／ドラッグでプロファイル位置を移動",
    labelExternalLoaded: "ローカル画像を表示中（ブラウザ内処理・送信なし）",
    resetPhantom: "合成ファントムに戻す",
    dropTitle: "ローカル画像の読み込み（任意）",
    dropDesc: "PNG / JPEG / WebP をここにドロップするか、クリックして選択。ブラウザ内で中央正方形切り抜き・256×256リサンプリングして処理し、外部へ送信されません。",
    dropInvalid: "未対応のファイル形式です。PNG / JPEG / WebP 画像を選択してください。",

    targetLabel: "右パネル／出力対象",
    targetWiener: "Wiener 整合変換",
    targetSoft: "理想ソフト参照",
    targetPhantom: "真のファントム",
    windowLabel: "ウィンドウ条件 (W / L)",
    windowLung: "肺野 (1500 / −600)",
    windowMed: "縦隔 (400 / 40)",
    windowFull: "全範囲 (2600 / 200)",
    windowGray: "自動 (0–255)",

    controlsHeading: "カーネル・フィルタ設定",
    sharpGainLabel: "シャープ強調ゲイン",
    noiseLevelLabel: "量子ノイズ (gain 1.15 基準 HU RMS)",
    sigmaSoftLabel: "目標ソフト帯域幅 σ",
    lambdaLabel: "Wiener 正則化 λ",
    cyclesPerPx: "cycles/px",

    metricsHeading: "定量評価指標（ソフト参照との比較）",
    metricsHeadingExternal: "入力スライスとの差分",
    metricsExternalNote: "読み込み画像には正解ソフト参照がありません。シャープ応答 H_sharp(r) は上のスライダー値を仮定（画像から推定していません）し、リサンプリング済み入力画像との差分を表示します。",
    metricsLambdaNote: "同ノイズソフト参照はシャープ画像と同一ノイズ実現を共有するため λ = 0 で一致します。ノイズなしソフト目標 H_soft·P に対しては非ゼロの λ でバイアス・バリアンス最小点を確認できます。",
    tableComparison: "比較対象",
    metricSharpVsSoft: "シャープ vs. ソフト参照",
    metricConvVsSoft: "Wiener vs. ソフト参照",
    metricConvVsClean: "Wiener vs. 無雑音ソフト",
    metricSharpVsInput: "入力 vs. フィルタ後",
    metricMaeAll: "MAE (全体)",
    metricMaeMid: "MAE [−200, 200] HU",
    metricRmse: "RMSE",
    metricMaxAbs: "最大 |Δ|",
    metricDiffScale: "差分スケール",

    profileHeading: "1次元ラインプロファイル",
    orientH: "水平",
    orientV: "垂直",
    landmarkRib: "肋骨皮質",
    landmarkBronchus: "気管支壁",
    landmarkVessel: "肺血管",
    landmarkGgo: "すりガラス影",
    profilePos: "ライン位置",
    profileAxisX: "座標 (pixels)",
    profileAxisY: "CT値 (HU)",
    profileAxisYPseudo: "疑似 HU",
    profileOvershoot: "最大エッジ差 (Sharp − Soft)",
    profileOvershootExt: "最大エッジ差 (Input − Filtered)",
    profilePeakSharp: "シャープ最大",
    profilePeakSoft: "ソフト最大",
    profilePeakFiltered: "フィルタ後最大",
    legendSharp: "シャープ入力",
    legendWiener: "Wiener 変換",
    legendSoft: "ソフト参照",
    legendPhantom: "真のファントム",
    legendEff: "実効応答 H_eff",

    spectrumHeading: "動径平均 2D FFT パワースペクトル・MTF",
    specTabPsd: "パワースペクトル (PSD)",
    specTabMtf: "伝達関数 (MTF)",
    specAxisX: "空間周波数 (cycles / pixel)",
    specAxisYPsd: "動径平均 PSD",
    specAxisYMtf: "利得 |H(r)|",
    specHannLabel: "2D Hann 窓",
    specNote:
      "中高周波帯（0.15–0.40 cycles/px）において、シャープカーネルによるエッジ強調とランプ量子ノイズの増幅、およびソフトカーネルによる減衰の違いが明瞭に分離されます。",
    mtfNote:
      "H_sharp(r) は中高周波を増幅してエッジオーバーシュートを生じ、H_soft(r) は減衰させます。既知カーネル Wiener フィルタ W(r) は2次周波数正則化 λ(r) を用いて実効応答 H_eff(r) = H_sharp(r)W(r) を H_soft(r) に整合させます。",

    fusionHeading: "深層モデルのHUレンジ融合（ct_kernel_conversion/fusion.py）",
    fusionDesc:
      "Pythonパッケージでは、2つのUNet-ResNet生成器の出力を partial モデルの予測HU値に基づく線形ランプで滑らかに融合します。[−200, 200] HU の軟部組織・気管支壁では partial モデル（[−300, 300] HU）、肺野・空気・骨では full モデル（[−2048, 4000] HU）が優勢となり、FOV外（−2048 HU）はそのまま保持されます。",
    fusionFullLabel: "w_full（Fullレンジモデル）",
    fusionPartLabel: "w_partial（Partialレンジモデル）",

    methodHeading: "モデルとファントム評価の概要",
    benchCaption: "パッケージベンチマーク（README.md）：ファントムDICOM 4スライス（Aquilion PRIME, FC51 → FC13）の評価結果：",
    benchSlice: "スライス",
    benchSharpMae: "シャープ入力 MAE (全体 / [−200, 200] HU)",
    benchConvMae: "変換融合後 MAE (全体 / [−200, 200] HU)",
    disclaimerSynthetic:
      "上のビューアで使用しているのは数式から生成した合成胸部ファントム（胸郭楕円・肋骨・脊椎・肺野・肺血管・気管支壁・すりガラス影）のみです。患者画像や臨床DICOMは docs/ に含まれていません。",
    footerText:
      "MIT License · ソースコード・学習済みPyTorch重み：github.com/shizuo-kaji/CTKernelConversion",
  },
};
