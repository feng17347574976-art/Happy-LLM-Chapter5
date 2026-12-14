
import torch
from transformers import AutoTokenizer

from model_config import ModelConfig
from transformer import Transformer


torch.set_num_threads(4)

tokenizer = AutoTokenizer.from_pretrained(
    r"..\data\tokenizer_full"
)

messages = [
    {"role": "system", "content": "你是一个AI助手。"},
    {"role": "user", "content": "你好，请介绍一下人工智能。"}
]

ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True
)

x = torch.tensor([ids], dtype=torch.long)

paths = {
    "Pretrained": r"..\checkpoints\pretrain_accum_test\checkpoint-2.pt",
    "SFT": r"..\checkpoints\sft_test\checkpoint-2.pt"
}

for name, path in paths.items():
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    config = ModelConfig(**checkpoint["model_config"])
    model = Transformer(args=config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    with torch.no_grad():
        logits = model(x).logits[0, -1]

        values, indices = torch.topk(logits, 5)

        generated = model.generate(
            x,
            stop_id=tokenizer.eos_token_id,
            max_new_tokens=12,
            temperature=0.0
        )

    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)

    print(
        "Top token IDs:",
        indices.tolist()
    )

    print(
        "Top tokens:",
        [repr(tokenizer.decode([i])) for i in indices.tolist()]
    )

    print(
        "Top logits:",
        [round(v.item(), 4) for v in values]
    )

    print(
        "Generated:",
        repr(tokenizer.decode(generated[0].tolist()))
    )
