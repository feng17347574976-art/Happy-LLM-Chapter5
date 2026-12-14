import json
from tqdm import tqdm


def split_text(text, chunk_size=512):
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def convert_message(data):
    message = [
        {"role": "system", "content": "你是一个AI助手"},
    ]

    for item in data:
        if item["from"] == "human":
            message.append({"role": "user", "content": item["value"]})
        elif item["from"] == "assistant":
            message.append({"role": "assistant", "content": item["value"]})

    return message


def prepare_pretrain_data(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as source:
        with open(output_file, "w", encoding="utf-8") as target:
            for line in tqdm(source, desc="Processing pretrain data"):
                if not line.strip():
                    continue

                item = json.loads(line)
                text = item["text"]

                for chunk in split_text(text):
                    target.write(
                        json.dumps({"text": chunk}, ensure_ascii=False) + "\n"
                    )


def prepare_sft_data(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as source:
        with open(output_file, "w", encoding="utf-8") as target:
            for line in tqdm(source, desc="Processing SFT data"):
                if not line.strip():
                    continue

                item = json.loads(line)
                message = convert_message(item["conversations"])

                target.write(
                    json.dumps(message, ensure_ascii=False) + "\n"
                )


if __name__ == "__main__":
    base_dir = r"E:\Python\Happy-LLM-Chapter5\data"

    prepare_pretrain_data(
        input_file=base_dir + r"\mobvoi_seq_monkey_general_open_corpus.jsonl",
        output_file=base_dir + r"\seq_monkey_datawhale.jsonl"
    )