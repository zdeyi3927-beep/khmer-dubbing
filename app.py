import os
import asyncio
import subprocess
import numpy as np
import librosa
import soundfile as sf
import gradio as gr
import edge_tts
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator

# ១. មុខងារវិភាគកម្រិតសំឡេង (Pitch) ដើម្បីកំណត់ភេទ និងវ័យតួអង្គ
def detect_voice_profile(audio_path, start_sec, end_sec):
    try:
        y, sr = librosa.load(audio_path, sr=16000, offset=start_sec, duration=max(0.5, end_sec - start_sec))
        f0, voiced_flag, _ = librosa.pyin(y, fmin=65, fmax=400)
        valid_f0 = f0[~np.isnan(f0)]
        
        if len(valid_f0) == 0:
            return "km-KH-PisethNeural", "+0Hz"
            
        mean_pitch = np.median(valid_f0)
        
        # កំណត់ប្រភេទតួអង្គផ្អែកលើហ្វ្រេកង់សំឡេង (Hz)
        if mean_pitch > 245:
            # ក្មេង (សំឡេងស្រួយខ្ពស់)
            return "km-KH-SreymomNeural", "+18Hz"
        elif mean_pitch > 165:
            # ស្រីពេញវ័យ
            return "km-KH-SreymomNeural", "+0Hz"
        elif mean_pitch < 110:
            # មនុស្សចាស់ប្រុស (សំឡេងគ្រលរទាប)
            return "km-KH-PisethNeural", "-12Hz"
        else:
            # ប្រុសពេញវ័យ
            return "km-KH-PisethNeural", "+0Hz"
    except Exception:
        return "km-KH-PisethNeural", "+0Hz"

# ២. មុខងារបង្កើតសំឡេងខ្មែរតាមរយៈ Edge-TTS
async def generate_khmer_tts(text, voice, pitch, output_mp3):
    communicate = edge_tts.Communicate(text=text, voice=voice, pitch=pitch)
    await communicate.save(output_mp3)

# ៣. មុខងារពន្លឿនសំឡេងកុំឱ្យលើសម៉ោងដើម (ការពារការនិយាយត្រួតលើគ្នា)
def fit_audio_to_duration(input_mp3, target_duration, output_wav):
    y, sr = librosa.load(input_mp3, sr=24000)
    current_duration = len(y) / sr
    
    if current_duration <= 0.1:
        sf.write(output_wav, np.zeros(int(target_duration * 24000)), 24000)
        return

    if current_duration > target_duration and target_duration > 0.3:
        speed_factor = min(current_duration / target_duration, 1.45)
        subprocess.run([
            "ffmpeg", "-y", "-i", input_mp3,
            "-filter:a", f"atempo={speed_factor}",
            "-ar", "24000", "-ac", "1", output_wav
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-i", input_mp3,
            "-ar", "24000", "-ac", "1", output_wav
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ៤. ដំណើរការបកប្រែ និងបញ្ចូលសំឡេងវីដេអូទាំងមូល
def process_video(video_path, keep_bg_music, progress=gr.Progress()):
    os.makedirs("work", exist_ok=True)
    raw_audio = "work/raw_audio.wav"
    
    progress(0.1, desc="កំពុងទាញយកសំឡេងចេញពីវីដេអូ...")
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", raw_audio
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    vocals_path = raw_audio
    bg_music_path = None

    if keep_bg_music:
        progress(0.25, desc="កំពុងបំបែកសំឡេងនិយាយ និងភ្លេងផ្ទៃខាងក្រោយ (Demucs)...")
        subprocess.run(["demucs", "--two-stems=vocals", "-o", "work/separated", raw_audio],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        vocals_path = "work/separated/htdemucs/raw_audio/vocals.wav"
        bg_music_path = "work/separated/htdemucs/raw_audio/no_vocals.wav"

    progress(0.45, desc="កំពុងស្តាប់ និងចាប់យកអក្សរចិន (Faster-Whisper)...")
    model = WhisperModel("medium", device="cuda", compute_type="float16")
    segments, _ = model.transcribe(vocals_path, language="zh", vad_filter=True)
    segments = list(segments)

    y_orig, sr_orig = librosa.load(raw_audio, sr=24000)
    total_samples = len(y_orig)
    final_dub_track = np.zeros(total_samples, dtype=np.float32)
    
    translator = GoogleTranslator(source='zh-CN', target='km')
    last_end_sample = 0
    subtitle_log = ""

    progress(0.60, desc="កំពុងបកប្រែទៅខ្មែរ និងបង្កើតសំឡេងតួអង្គ...")
    for idx, seg in enumerate(segments):
        zh_text = seg.text.strip()
        if not zh_text:
            continue
            
        try:
            km_text = translator.translate(zh_text)
        except Exception:
            km_text = zh_text

        voice, pitch = detect_voice_profile(vocals_path, seg.start, seg.end)
        
        seg_mp3 = f"work/seg_{idx}.mp3"
        seg_wav = f"work/seg_{idx}.wav"
        
        asyncio.run(generate_khmer_tts(km_text, voice, pitch, seg_mp3))
        
        next_start = segments[idx + 1].start if idx + 1 < len(segments) else (total_samples / 24000)
        available_duration = max(seg.end - seg.start, min(next_start - seg.start - 0.05, (seg.end - seg.start) * 1.35))
        
        fit_audio_to_duration(seg_mp3, available_duration, seg_wav)
        
        if os.path.exists(seg_wav):
            y_seg, _ = librosa.load(seg_wav, sr=24000)
            start_sample = max(int(seg.start * 24000), last_end_sample + int(0.05 * 24000))
            end_sample = min(start_sample + len(y_seg), total_samples)
            
            copy_len = end_sample - start_sample
            if copy_len > 0:
                final_dub_track[start_sample:end_sample] += y_seg[:copy_len]
                last_end_sample = end_sample

        role_label = "ស្រី/ក្មេង" if "Sreymom" in voice else "ប្រុស/ចាស់"
        subtitle_log += f"[{seg.start:.1f}s - {seg.end:.1f}s] ({role_label} {pitch})\nចិន: {zh_text}\nខ្មែរ: {km_text}\n{'-'*40}\n"

    progress(0.85, desc="កំពុងបញ្ចូលសំឡេងខ្មែរ និងភ្លេងទៅក្នុងវីដេអូ...")
    dub_only_wav = "work/dub_only.wav"
    sf.write(dub_only_wav, final_dub_track, 24000)

    final_mixed_wav = "work/final_audio.wav"
    if keep_bg_music and bg_music_path and os.path.exists(bg_music_path):
        subprocess.run([
            "ffmpeg", "-y", "-i", dub_only_wav, "-i", bg_music_path,
            "-filter_complex", "[0:a]volume=1.2[a1];[1:a]volume=0.7[a2];[a1][a2]amix=inputs=2:duration=first",
            final_mixed_wav
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        final_mixed_wav = dub_only_wav

    output_video = "work/output_khmer_dubbed.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-i", video_path, "-i", final_mixed_wav,
        "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", "-shortest", output_video
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    progress(1.0, desc="រួចរាល់!")
    return output_video, subtitle_log

# ៥. បង្កើតផ្ទាំងបញ្ជា (Web Interface)
with gr.Blocks(title="កម្មវិធីបកប្រែវីដេអូចិនទៅខ្មែរ AI") as demo:
    gr.Markdown("## 🎬 កម្មវិធីបកប្រែវីដេអូចិនទៅខ្មែរ និងបញ្ចូលសំឡេង AI ស្វ័យប្រវត្តិ")
    with gr.Row():
        with gr.Column():
            input_vid = gr.Video(label="បញ្ចូលវីដេអូភាសាចិន (MP4)")
            bg_music_chk = gr.Checkbox(label="រក្សាភ្លេង និងសំឡេងផ្ទៃខាងក្រោយដើម (Demucs)", value=True)
            run_btn = gr.Button("ចាប់ផ្តើមបកប្រែ និងបញ្ចូលសំឡេង", variant="primary")
        with gr.Column():
            output_vid = gr.Video(label="វីដេអូបកប្រែភាសាខ្មែររួចរាល់")
            sub_box = gr.Textbox(label="អត្ថបទបកប្រែ និងការបែងចែកតួអង្គ", lines=12)

    run_btn.click(fn=process_video, inputs=[input_vid, bg_music_chk], outputs=[output_vid, sub_box])

if __name__ == "__main__":
    demo.launch(share=True)
