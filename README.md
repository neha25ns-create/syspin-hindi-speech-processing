# IISc SYSPIN Hindi Speech Dataset Pipeline

A production-grade preprocessing and analysis pipeline optimized for the Indian Institute of Science (IISc) SYSPIN Hindi Female Speech dataset. This project extracts deep-nested JSON metadata, maps text transcripts 1:1 against thousands of audio tracks, normalizes sample rates, isolates anomalous speech segments, and outputs model-ready dataset training splits.

## 📊 Pipeline & Dataset Insights

### 1. Data Characterization
- **Total Matched Tracks:** 22,058 synchronized `.wav` stems.
- **Audio Configuration:** Resampled to 22,050 Hz, single-channel (`male_mono` tag formatting applied).

### 2. Exploratory Data Analysis
The repository includes comprehensive statistical visualizations tracking the relationship between Devanagari text parameters and audio outputs:
- `distributions.png`: Shows the spread of acoustic durations, text lengths, and pace metrics (seconds per character).
- `text_vs_audio_trends.png`: Illustrates statistical boundaries (Mean, Median, Std Dev) of durations relative to transcript lengths.
- `top_50_words.png` & `bottom_50_words.png`: Lexical frequency distributions mapping high-density vs. rare terminology.

### 3. Data Splits & Deliverables
The dataset is cleanly distributed into a **90% Training / 10% Testing** configuration with zero sample leakage:
- `metadata_train.csv`: Ready for TTS framework ingest (No headers, absolute path tracking).
- `metadata_test.csv`: Evaluation hold-out dataset.
- `anomaly_report.txt`: Automated audit file flagging outliers, clipped segments, and tracks falling outside standard Z-Score pace boundaries.
