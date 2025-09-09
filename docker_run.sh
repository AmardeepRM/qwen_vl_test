docker run --gpus all \
  -it --rm \
  -v /home/amar/workspace/qwen/Qwen2.5-VL/models:/workspace/models \
  -v /home/amar/workspace/qwen/Qwen2.5-VL/videos:/workspace/videos \
  -v /home/amar/workspace/qwen/Qwen2.5-VL/outputs:/workspace/outputs \
  --name qwen_inference \
  qwen_2.5_vl:v1
