from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

import os
import time
import logging

import cv2
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from qwen_omni_utils import process_mm_info


class InferenceRequest(BaseModel):
    system_prompt: str
    user_prompt: str
    video_path: Optional[str] = None


app = FastAPI(title="Qwen Omni Inference API")


# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("qwen-omni-api")


model_path = "Qwen/Qwen2.5-Omni-3B"
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="flash_attention_2",
)
processor = Qwen2_5OmniProcessor.from_pretrained(model_path)


def get_video_properties(video_path: str) -> Dict[str, Any]:
    """Return basic video properties for logging/diagnostics."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "width": None,
            "height": None,
            "fps": None,
            "frame_count": None,
            "duration_seconds": None,
        }
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = (frame_count / fps) if fps and fps > 0 else None
    cap.release()
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_seconds": duration,
    }


def inference(video_path: str, prompt: str, sys_prompt: str):
    properties = get_video_properties(video_path)
    logger.info(
        "Video properties | path=%s width=%s height=%s fps=%s frames=%s duration=%.3fs",
        video_path,
        properties.get("width"),
        properties.get("height"),
        properties.get("fps"),
        properties.get("frame_count"),
        (properties.get("duration_seconds") or 0.0),
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [
                {"type": "video", "video": video_path},
                {"type": "text", "text": prompt},
            ]
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )
    inputs = inputs.to(model.device).to(model.dtype)

    start_time = time.time()
    output = model.generate(**inputs, use_audio_in_video=False, return_audio=False)
    elapsed = time.time() - start_time

    text = processor.batch_decode(
        output, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    logger.info("Processed video %s in %.3f seconds", video_path, elapsed)
    return text, properties, elapsed


@app.post("/inference")
def run_inference(req: InferenceRequest):
    # If a video path is provided, process just that video
    if req.video_path and str(req.video_path).strip():
        result, props, elapsed = inference(
            video_path=req.video_path,
            prompt=req.user_prompt,
            sys_prompt=req.system_prompt,
        )
        # Keep backward-compatible shape for single video use
        return {
            "response": result[0]
            if isinstance(result, list) and len(result) > 0
            else result,
            "properties": props,
            "time_taken_to_process": elapsed,
        }

    # Otherwise, run inference for each video file in the current directory
    video_exts = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".MP4", ".MOV")
    # Create duplicates in candidates by including each file twice
    candidates: List[str] = [
        f for f in os.listdir(".") if os.path.isfile(f) and f.endswith(video_exts)
    ]
    if not candidates:
        logger.warning("No video files found in current directory for batch inference.")
        return {"responses": []}

    responses = []
    for path in candidates:
        result, props, elapsed = inference(
            video_path=path, prompt=req.user_prompt, sys_prompt=req.system_prompt
        )
        responses.append(
            {
                "video": path,
                "response": result[0]
                if isinstance(result, list) and len(result) > 0
                else result,
                "properties": props,
                "time_taken_to_process": elapsed,
            }
        )

    return {"responses": responses}


