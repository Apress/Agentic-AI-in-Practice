# frames where the picture changes by more than 30%
ffmpeg -i lecture.mp4 -vf "select='gt(scene,0.3)',showinfo" \
       -fps_mode vfr frames/%04d.png 2> frames.log
# 16 kHz mono audio for speech-to-text with timestamps
ffmpeg -i lecture.mp4 -ac 1 -ar 16000 audio.wav
