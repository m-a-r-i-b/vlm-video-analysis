from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from qwen_omni_utils import process_mm_info


class InferenceRequest(BaseModel):
    system_prompt: str
    user_prompt: str
    video_path: Optional[str] = "./masked_man.mp4"


app = FastAPI(title="Qwen Omni Inference API")


model_path = "Qwen/Qwen2.5-Omni-3B"
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="flash_attention_2",
)
processor = Qwen2_5OmniProcessor.from_pretrained(model_path)


def inference(video_path: str, prompt: str, sys_prompt: str):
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
    inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=False)
    inputs = inputs.to(model.device).to(model.dtype)

    output = model.generate(**inputs, use_audio_in_video=False, return_audio=False)

    text = processor.batch_decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return text


@app.post("/inference")
def run_inference(req: InferenceRequest):
    result = inference(video_path=req.video_path, prompt=req.user_prompt, sys_prompt=req.system_prompt)
    return {"response": result[0] if isinstance(result, list) and len(result) > 0 else result}


