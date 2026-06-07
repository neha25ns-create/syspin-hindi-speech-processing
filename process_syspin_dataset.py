import os
import re
import json
import math
import zipfile
import tarfile
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import soundfile as sf
from sklearn.model_selection import train_test_split

# Set visualization style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# ==========================================
# CONFIGURATION & PATHS
# ==========================================
TAR_GZ_PATH = "/content/syspin_hindi_female.tar.gz"
EXTRACT_TARGET = "/content/syspin_hindi_female_extracted"

# 1. Automatically Extract Archive if not already done
if not os.path.exists(EXTRACT_TARGET):
    if os.path.exists(TAR_GZ_PATH):
        print(f"📦 Extracting {TAR_GZ_PATH} to {EXTRACT_TARGET}... This might take a moment.")
        os.makedirs(EXTRACT_TARGET, exist_ok=True)
        with tarfile.open(TAR_GZ_PATH, "r:gz") as tar:
            tar.extractall(path=EXTRACT_TARGET)
        print("✅ Extraction complete!")
    else:
        print(f"❌ Critical Error: Compressed archive '{TAR_GZ_PATH}' not found in /content/")

# 2. Map Audio Pool
print("🔍 Mapping workspace audio files...")
all_discovered_files = []
wav_pool = {}

for root, dirs, files in os.walk(EXTRACT_TARGET):
    for file in files:
        fp = os.path.join(root, file)
        all_discovered_files.append(fp)
        if file.endswith('.wav'):
            wav_pool[file.lower()] = fp

print(f"✅ Audio pool maps to {len(wav_pool)} indexed .wav stems.")

# Explicit Target JSON file discovered from your workspace run
METADATA_PATH = "/content/syspin_hindi_female_extracted/IISc_SYSPIN_Data/IISc_SYSPINProject_Hindi_Female_Spk001_HC/IISc_SYSPINProject_Hindi_Female_Spk001_HC_Transcripts.json"

OUTPUT_DIR = "wav_20k"          
TARGET_SR = 22050               
os.makedirs(OUTPUT_DIR, exist_ok=True)
generated_files = []

# ==========================================
# HYPER-ROBUST JSON & DATASET LOADING MODULE
# ==========================================
print("\n--- Task 1: Dataset Loading & Inspection ---")

def load_dataset_from_json(json_path):
    if not os.path.exists(json_path):
        print(f"❌ Target path does not exist: {json_path}")
        return []
    
    data_list = []
    print(f"Parsing structural JSON transcript records from: {json_path}")
    
    try:
        with open(json_path, 'r', encoding='utf-8', errors='ignore') as f:
            json_data = json.load(f)
            print("🔍 JSON parsed successfully.")
            
            if isinstance(json_data, dict) and 'Transcripts' in json_data:
                transcript_block = json_data['Transcripts']
                print(f"🎯 Found 'Transcripts' block with {len(transcript_block)} raw inner items.")
                
                if isinstance(transcript_block, dict):
                    for key, value in transcript_block.items():
                        # Standardize audio stem string formats
                        audio_key = key if key.lower().endswith('.wav') else f"{key}.wav"
                        transcript = ""
                        
                        # Type-agnostic inner extraction logic
                        if isinstance(value, str):
                            transcript = value
                        elif isinstance(value, dict):
                            # Try known keys first
                            for common_key in ['text', 'transcript', 'sentence', 'transcription', 'cleaned_text']:
                                if common_key in value:
                                    transcript = value[common_key]
                                    break
                            # Fallback: Extract the first string property found in the nested dictionary
                            if not transcript:
                                for v in value.values():
                                    if isinstance(v, str) and len(v.strip()) > 0:
                                        transcript = v
                                        break
                        elif isinstance(value, list) and len(value) > 0:
                            if isinstance(value[0], str):
                                transcript = value[0]
                            elif isinstance(value[0], dict):
                                transcript = value[0].get('text', value[0].get('transcript', ''))
                        
                        if transcript:
                            data_list.append({
                                'audio_file': audio_key,
                                'text': str(transcript),
                                'speaker_name': 'male_mono'
                            })
                            
                elif isinstance(transcript_block, list):
                    for item in transcript_block:
                        if isinstance(item, dict):
                            audio_key = item.get('audio_file', item.get('id', item.get('key', item.get('filename', ''))))
                            transcript = item.get('text', item.get('transcript', item.get('sentence', '')))
                            
                            if not transcript:
                                for v in item.values():
                                    if isinstance(v, str) and (len(v) > 0 and not v.endswith('.wav')):
                                        transcript = v
                                        break
                                        
                            if audio_key and transcript:
                                audio_key = str(audio_key) if str(audio_key).lower().endswith('.wav') else f"{audio_key}.wav"
                                data_list.append({
                                    'audio_file': audio_key,
                                    'text': str(transcript),
                                    'speaker_name': 'male_mono'
                                })
            else:
                print("❌ 'Transcripts' parent key missing entirely from root object context.")
                                    
    except Exception as e:
        print(f"  ❌ Standard JSON engine failed: {e}")
        
    return data_list

# Run the type-agnostic target mapping loader
dataset = load_dataset_from_json(METADATA_PATH)

if not dataset:
    print("❌ Critical Error: Unable to extract structured text keys via fallback wrapper strategies.")
else:
    df_meta = pd.DataFrame(dataset)
    print(f"Total raw metadata records loaded: {len(df_meta)}")

    # Coordinate physical disk alignments and drop entries without corresponding wav files
    resolved_data = []
    for idx, row in df_meta.iterrows():
        stem_key = os.path.basename(row['audio_file']).lower()
        if stem_key in wav_pool:
            row_copy = row.copy()
            row_copy['resolved_absolute_path'] = wav_pool[stem_key]
            row_copy['audio_file'] = stem_key
            resolved_data.append(row_copy)

    if resolved_data:
        df_meta = pd.DataFrame(resolved_data)
        
        # Deduplicate entry matrix so audio stems have a unique 1:1 mapping
        df_meta = df_meta.drop_duplicates(subset=['audio_file']).reset_index(drop=True)
        print(f"✅ Successfully synchronized and verified {len(df_meta)} unique matches against disk storage!")

        # ==========================================
        # 2 & 5. DURATION, TEXT ANALYSIS & PROCESSING
        # ==========================================
        print("\n--- Task 2 & 5: Audio Processing & Text Analysis ---")

        durations = []
        text_lengths = []
        sec_per_char_list = []
        short_audios = []

        def clean_text(text):
            # Preserves structural punctuation alongside standard Devanagari script blocks
            return re.sub(r'[^\w\s\.\,\?\!\'\-\u0900-\u097F]', '', text)

        print("Processing and Resampling audio files to 22050 Hz... This may take a while.")
        for idx, row in df_meta.iterrows():
            target_src_path = row['resolved_absolute_path']
                
            try:
                # Load audio and force resample parameter
                y, sr = librosa.load(target_src_path, sr=TARGET_SR)
                duration = librosa.get_duration(y=y, sr=sr)
                
                # Write resampled audio tracking structure
                target_out_path = os.path.join(OUTPUT_DIR, row['audio_file'])
                sf.write(target_out_path, y, sr)
                
                durations.append(duration)
                cleaned_txt = clean_text(row['text'])
                df_meta.at[idx, 'text'] = cleaned_txt
                
                char_count = len(cleaned_txt)
                text_lengths.append(char_count)
                
                sec_per_char = duration / char_count if char_count > 0 else 0
                sec_per_char_list.append(sec_per_char)
                
                if duration < 0.5:
                    short_audios.append((row['audio_file'], duration))
            except Exception:
                durations.append(np.nan)
                text_lengths.append(np.nan)
                sec_per_char_list.append(np.nan)

        df_meta['duration'] = durations
        df_meta['text_length'] = text_lengths
        df_meta['sec_per_char'] = sec_per_char_list
        df_meta = df_meta.dropna().reset_index(drop=True)

        total_duration_hours = df_meta['duration'].sum() / 3600.0
        print(f"Total dataset volume duration: {total_duration_hours:.2f} hours")
        print(f"Total audio samples processed successfully: {len(df_meta)}")

        # ==========================================
        # 3. STATISTICS: TEXT VS AUDIO TRENDS
        # ==========================================
        print("\n--- Task 3: Generating Text vs Audio Trend Plots ---")
        stats_by_len = df_meta.groupby('text_length')['duration'].agg(['mean', 'median', 'std']).reset_index()

        fig, axes = plt.subplots(3, 1, figsize=(12, 18))
        sns.lineplot(data=stats_by_len, x='text_length', y='mean', ax=axes[0], color='blue')
        axes[0].set_title('Text Length vs Mean Audio Duration')
        axes[0].set_ylabel('Mean Duration (s)')

        sns.lineplot(data=stats_by_len, x='text_length', y='median', ax=axes[1], color='green')
        axes[1].set_title('Text Length vs Median Audio Duration')
        axes[1].set_ylabel('Median Duration (s)')

        sns.lineplot(data=stats_by_len, x='text_length', y='std', ax=axes[2], color='red')
        axes[2].set_title('Text Length vs Standard Deviation of Audio Duration')
        axes[2].set_ylabel('Std Dev of Duration')

        plt.tight_layout()
        plot1_path = 'text_vs_audio_trends.png'
        plt.savefig(plot1_path)
        generated_files.append(plot1_path)
        plt.show()

        # ==========================================
        # 4. WORD FREQUENCY
        # ==========================================
        print("\n--- Task 4: Generating Word Frequency Visualizations ---")
        all_words = []
        for text in df_meta['text']:
            words = re.findall(r'\b\w+\b', text.lower())
            all_words.extend(words)

        word_counts = Counter(all_words)
        top_50 = word_counts.most_common(50)
        bottom_50 = sorted(word_counts.items(), key=lambda x: x[1])[:50]

        if top_50:
            plt.figure(figsize=(15, 6))
            sns.barplot(x=[w[0] for w in top_50], y=[w[1] for w in top_50], palette="Blues_r")
            plt.xticks(rotation=90)
            plt.title("Top 50 Most Frequent Words")
            plt.tight_layout()
            plot2_path = 'top_50_words.png'
            plt.savefig(plot2_path)
            generated_files.append(plot2_path)
            plt.show()

        if bottom_50:
            plt.figure(figsize=(15, 6))
            sns.barplot(x=[w[0] for w in bottom_50], y=[w[1] for w in bottom_50], palette="Reds")
            plt.xticks(rotation=90)
            plt.title("Bottom 50 Least Frequent Words")
            plt.tight_layout()
            plot3_path = 'bottom_50_words.png'
            plt.savefig(plot3_path)
            generated_files.append(plot3_path)
            plt.show()

        # ==========================================
        # 5 & 6. DISTRIBUTION PLOTS & IRREGULARITIES
        # ==========================================
        print("\n--- Task 5 & 6: Distributions and Irregularity Flags ---")
        avg_sec_per_char = df_meta['sec_per_char'].mean()
        std_sec_per_char = df_meta['sec_per_char'].std()

        fig, axes = plt.subplots(3, 1, figsize=(10, 15))
        sns.histplot(df_meta['duration'], kde=True, ax=axes[0], color='purple')
        axes[0].set_title('Distribution of Audio Durations')

        sns.histplot(df_meta['text_length'], kde=True, ax=axes[1], color='teal')
        axes[1].set_title('Distribution of Text Lengths')

        sns.histplot(df_meta['sec_per_char'], kde=True, ax=axes[2], color='orange')
        axes[2].set_title('Distribution of Seconds Per Character')
        plt.tight_layout()
        plot4_path = 'distributions.png'
        plt.savefig(plot4_path)
        generated_files.append(plot4_path)
        plt.show()

        anomaly_report_path = "anomaly_report.txt"
        with open(anomaly_report_path, "w") as f:
            f.write(f"Seconds per character -> Average: {avg_sec_per_char:.4f}s, Std Dev: {std_sec_per_char:.4f}s\n")
            f.write(f"Audio files shorter than 0.5 seconds: {len(short_audios)}\n")
            for file, dur in short_audios:
                f.write(f"  - {file} ({dur:.2f}s)\n")
            
            threshold = 2.5
            lower_bound = avg_sec_per_char - (threshold * std_sec_per_char)
            upper_bound = avg_sec_per_char + (threshold * std_sec_per_char)
            outliers = df_meta[(df_meta['sec_per_char'] < lower_bound) | (df_meta['sec_per_char'] > upper_bound)]
            
            f.write(f"\nIdentified {len(outliers)} anomalous samples via Z-Score threshold filtering:\n")
            f.write(outliers[['audio_file', 'text_length', 'duration', 'sec_per_char']].to_string())

        generated_files.append(anomaly_report_path)

        # ==========================================
        # FINAL STEP: METADATA EXPORTS & DATA SPLITS
        # ==========================================
        print("\n--- Saving Modified Metadata and Dataset Splits ---")
        df_meta['audio_file'] = df_meta['audio_file'].apply(lambda x: os.path.join(OUTPUT_DIR, os.path.basename(x)))
        df_meta['speaker_name'] = 'male_mono'

        final_csv_data = df_meta[['audio_file', 'text', 'speaker_name']]
        train_df, test_df = train_test_split(final_csv_data, test_size=0.10, random_state=42)

        train_path = 'metadata_train.csv'
        test_path = 'metadata_test.csv'
        all_processed_path = 'metadata_all_processed.csv'

        # Write data splits to disk cleanly
        train_df.to_csv(train_path, index=False, header=False)
        test_df.to_csv(test_path, index=False, header=False)
        final_csv_data.to_csv(all_processed_path, index=False)

        generated_files.extend([train_path, test_path, all_processed_path])

        # ==========================================
        # GENERATING FINAL COMPRESSED OUTPUT
        # ==========================================
        print("\n--- Packaging Final Submission Files ---")
        zip_output_name = "evaluation_outputs.zip"

        with zipfile.ZipFile(zip_output_name, 'w') as zipf:
            for file in generated_files:
                if os.path.exists(file):
                    zipf.write(file)
                    print(f"Added to archive: {file}")
                    
            for root, dirs, files in os.walk(OUTPUT_DIR):
                for file in files:
                    file_path = os.path.join(root, file)
                    archive_name = os.path.relpath(file_path, os.path.dirname(OUTPUT_DIR))
                    zipf.write(file_path, archive_name)

        print(f"\n🎉 SUCCESS! All evaluation outputs bundled cleanly into: '{zip_output_name}'")
    else:
        print("❌ Process halted. No physical files could be matched to the JSON records.")