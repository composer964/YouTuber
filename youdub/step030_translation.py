# -*- coding: utf-8 -*-
import json
import os
import re
from openai import OpenAI
from google import genai
from dotenv import load_dotenv
import time
from loguru import logger

load_dotenv()
os.environ['http_proxy'] = 'http://127.0.0.1:7890'
os.environ['https_proxy'] = 'http://127.0.0.1:7890'
model_name = os.getenv('MODEL_NAME', 'gemini-2.5-flash')
print(f'using model {model_name}')
if model_name == "01ai/Yi-34B-Chat-4bits":
    extra_body = {
        'repetition_penalty': 1.1,
        'stop_token_ids': [7]
    }
else:
    extra_body = {
        # 'repetition_penalty': 1.1,
    }
def get_necessary_info(info: dict):
    return {
        'title': info['title'],
        'uploader': info['uploader'],
        'description': info['description'],
        'upload_date': info['upload_date'],
        'categories': info['categories'],
        'tags': info['tags'],
    }


def ensure_transcript_length(transcript, max_length=4000):
    mid = len(transcript)//2
    before, after = transcript[:mid], transcript[mid:]
    length = max_length//2
    return before[:length] + after[-length:]
def summarize(info, transcript, target_language='简体中文'):
    client = OpenAI(
    # This is the default and can be omitted
    base_url=os.getenv('OPENAI_API_BASE', 'https://generativelanguage.googleapis.com/v1beta/openai/'),
    api_key=os.getenv('GEMINI_API_KEY')
)
#     client = genai.Client()
    transcript = ' '.join(line['text'] for line in transcript)
    transcript = ensure_transcript_length(transcript, max_length=2000)
    info_message = f'Title: "{info["title"]}" ". '
    # info_message = ''
    
    full_description = f'The following is the full content of the video:\n{info_message}\n{transcript}\n{info_message}\nAccording to the above content, detailedly Summarize the video in JSON format:\n```json\n{{"title": "", "summary": ""}}\n```'
    
    messages = [
        {'role': 'system',
            'content': f'You are a expert in the field of this video. Please detailedly summarize the video in JSON format.\n```json\n{{"title": "the title of the video", "summary", "the summary of the video"}}\n```'},
        {'role': 'user', 'content': full_description},
    ]
    retry_message=''
    success = False
    for retry in range(3):
        try:
            messages = [
                {'role': 'system', 'content': f'You are a expert in the field of this video. Please summarize the video in JSON format.\n```json\n{{"title": "the title of the video", "summary", "the summary of the video"}}\n```'},
                {'role': 'user', 'content': full_description+retry_message},
            ]
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                timeout=240,
                extra_body=extra_body
            )
            summary = response.choices[0].message.content.replace('\n', '')
            if '视频标题' in summary:
                raise Exception("包含“视频标题”")
            logger.info(summary)
            summary = re.findall(r'\{.*?\}', summary)[0]
            summary = json.loads(summary)
            summary = {
                'title': summary['title'].replace('title:', '').strip(),
                'summary': summary['summary'].replace('summary:', '').strip()
            }
            if 'title' in summary['title']:
                raise Exception('Invalid summary')
            success = True
            break
        except Exception as e:
            retry_message += '\nSummarize the video in JSON format:\n```json\n{"title": "", "summary": ""}\n```'
            logger.warning(f'总结失败\n{e}')
            time.sleep(1)
    if not success:
        raise Exception(f'总结失败')
        
    title = summary['title']
    summary = summary['summary']
    tags = info['tags']
    messages = [
        {'role': 'system',
         'content': f'''You are a native, online-savvy creator in {target_language}.
        Your task is NOT to translate literally. Instead, localize (transcreate) the given video title and summary into {target_language} so they feel natural and engaging for {target_language} internet audiences.

        Requirements:
        - Title: catchy, click-worthy, with strong internet vibe in {target_language}. You may use popular slang moderately if it fits.
        - Summary: concise but compelling; highlight the hook, key takeaways, and why it matters. Keep it exciting, not dry.
        - Do NOT add facts that are not present in the original content. No hallucinations.
        - Keep meaning faithful while upgrading tone and readability.
        - Output ONLY valid JSON, no extra text.

        JSON format:
        ```json
        {{
          "title": "localized, viral-style title in {target_language}",
          "summary": "localized, engaging summary in {target_language}",
          "tags": ["tag1", "tag2", "tag3"]
        }}
        ```'''}
        ,
        {'role': 'user',
         'content': f'''Input (source language):
        - Title: "{title}"
        - Summary: "{summary}"
        - Tags: {tags}

        Task:
        Localize (transcreate) them into {target_language} for {target_language} internet audiences:
        - Make the title catchy and viral-style.
        - Make the summary engaging and easy to skim.
        - Keep facts faithful; do not invent anything not present in the input.

        Output ONLY valid JSON:
        ```json
        {{
          "title": "",
          "summary": "",
          "tags": []
        }}
        ```'''}
        ,
    ]
    while True:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                timeout=240,
                extra_body=extra_body
            )
            summary = response.choices[0].message.content.replace('\n', '')
            logger.info(summary)
            summary = re.findall(r'\{.*?\}', summary)[0]
            summary = json.loads(summary)
            if target_language in summary['title'] or target_language in summary['summary']:
                raise Exception('Invalid translation')
            title = summary['title'].strip()
            if (title.startswith('"') and title.endswith('"')) or (title.startswith('“') and title.endswith('”')) or (title.startswith('‘') and title.endswith('’')) or (title.startswith("'") and title.endswith("'")) or (title.startswith('《') and title.endswith('》')):
                title = title[1:-1]
            result = {
                'title': title,
                'author': info['uploader'],
                'summary': summary['summary'],
                'tags': summary['tags'],
                'language': target_language
            }
            return result
        except Exception as e:
            logger.warning(f'总结翻译失败\n{e}')
            time.sleep(1)


def translation_postprocess(result):
    result = re.sub(r'\（[^)]*\）', '', result)
    result = result.replace('...', '，')
    result = re.sub(r'(?<=\d),(?=\d)', '', result)
    result = result.replace('²', '的平方').replace(
        '————', '：').replace('——', '：').replace('°', '度')
    result = result.replace("AI", '人工智能')
    result = result.replace('变压器', "Transformer")
    return result

def valid_translation(text, translation):
    
    if (translation.startswith('```') and translation.endswith('```')):
        translation = translation[3:-3]
        return True, translation_postprocess(translation)
    
    if (translation.startswith('“') and translation.endswith('”')) or (translation.startswith('"') and translation.endswith('"')):
        translation = translation[1:-1]
        return True, translation_postprocess(translation)
    
    if '翻译' in translation and '：“' in translation and '”' in translation:
        translation = translation.split('：“')[-1].split('”')[0]
        return True, translation_postprocess(translation)
    
    if '翻译' in translation and '："' in translation and '"' in translation:
        translation = translation.split('："')[-1].split('"')[0]
        return True, translation_postprocess(translation)

    if '翻译' in translation and ':"' in translation and '"' in translation:
        translation = translation.split('："')[-1].split('"')[0]
        return True, translation_postprocess(translation)

    # if len(text) <= 10:
    #     if len(translation) > 15:
    #         return False, f'Only translate the following sentence and give me the result.'
    # elif len(translation) > len(text):
    #     return False, f'The translation is too long. Only translate the following sentence and give me the result.'
    
    forbidden = ['翻译', '这句', '\n', '简体中文', '中文', 'translate', 'Translate', 'translation', 'Translation']
    translation = translation.strip()
    for word in forbidden:
        if word in translation:
            
            return False, f"Don't include `{word}` in the translation. Only translate the following sentence and give me the result."
    
    return True, translation_postprocess(translation)
# def split_sentences(translation, punctuations=['。', '？', '！', '\n', '”', '"']):
#     def is_punctuation(char):
#         return char in punctuations
    
#     output_data = []
#     for item in translation:
#         start = item['start'] 
#         text = item['text']
#         speaker = item['speaker']
#         translation = item['translation']
#         sentence_start = 0
#         duration_per_char = (item['end'] - item['start']) / len(translation)
#         for i, char in enumerate(translation):
#             # If the character is a punctuation, split the sentence
#             if not is_punctuation(char) and i != len(translation) - 1:
#                 continue
#             if i - sentence_start < 5 and i != len(translation) - 1:
#                 continue
#             if i < len(translation) - 1 and is_punctuation(translation[i+1]):
#                 continue
#             sentence = translation[sentence_start:i+1]
#             sentence_end = start + duration_per_char * len(sentence)

#             # Append the new item
#             output_data.append({
#                 "start": round(start, 3),
#                 "end": round(sentence_end, 3),
#                 "text": text,
#                 "speaker": speaker,
#                 "translation": sentence
#             })

#             # Update the start for the next sentence
#             start = sentence_end
#             sentence_start = i + 1
#     return output_data


def split_text_into_sentences(para):
    para = re.sub('([。！？\?])([^，。！？\?”’》])', r"\1\n\2", para)  # 单字符断句符
    para = re.sub('(\.{6})([^，。！？\?”’》])', r"\1\n\2", para)  # 英文省略号
    para = re.sub('(\…{2})([^，。！？\?”’》])', r"\1\n\2", para)  # 中文省略号
    para = re.sub('([。！？\?][”’])([^，。！？\?”’》])', r'\1\n\2', para)
    # 如果双引号前有终止符，那么双引号才是句子的终点，把分句符\n放到双引号后，注意前面的几句都小心保留了双引号
    para = para.rstrip()  # 段尾如果有多余的\n就去掉它
    # 很多规则中会考虑分号;，但是这里我把它忽略不计，破折号、英文双引号等同样忽略，需要的再做些简单调整即可。
    return para.split("\n")

def split_sentences(translation):
    output_data = []
    for item in translation:
        start = item['start']
        text = item['text']
        speaker = item['speaker']
        translation_text = item['translation']
        sentences = split_text_into_sentences(translation_text)
        duration_per_char = (item['end'] - item['start']
                             ) / len(translation_text)
        sentence_start = 0
        for sentence in sentences:
            sentence_end = start + duration_per_char * len(sentence)

            # Append the new item
            output_data.append({
                "start": round(start, 3),
                "end": round(sentence_end, 3),
                "text": text,
                "speaker": speaker,
                "translation": sentence
            })

            # Update the start for the next sentence
            start = sentence_end
            sentence_start += len(sentence)
    return output_data
    
import os
import time
import json
import re
from collections import OrderedDict
from openai import OpenAI


import os
import time
import json
import re
from collections import OrderedDict
from openai import OpenAI


def _strip_json(text: str) -> str:
    """尽量从模型输出中提取 JSON（兼容 ```json ... ``` 以及前后夹带废话）。"""
    if not text:
        return ""
    s = text.strip()

    # 去掉代码块包裹
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\s*```$", "", s).strip()

    # 截取第一个 { 到最后一个 }
    l = s.find("{")
    r = s.rfind("}")
    if l != -1 and r != -1 and r > l:
        s = s[l:r + 1]
    return s


def _safe_load_json(text: str) -> dict:
    s = _strip_json(text)
    return json.loads(s)


def _build_sentence_groups(transcript: list) -> "OrderedDict":
    """
    以 sentence_id 分组，保持首次出现顺序。
    value: [(original_index, line_dict), ...]
    """
    groups = OrderedDict()
    for idx, line in enumerate(transcript):
        sid = line.get("sentence_id")
        if sid is None:
            sid = f"__no_sid__{idx}"
        groups.setdefault(sid, []).append((idx, line))
    return groups


def _normalize_chunk_item(item):
    """
    兼容 chunks 元素为 str / {"text": "..."} / 其他结构。
    你的异常日志基本就是这里需要兜底。
    """
    if isinstance(item, str):
        return item

    if isinstance(item, dict):
        # 常见返回：{"text": "..."} / {"translation": "..."} 等
        for k in ("text", "translation", "subtitle", "content"):
            v = item.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        # 兜底：压缩成 JSON 字符串（尽量不走到这一步）
        return json.dumps(item, ensure_ascii=False)

    if item is None:
        return ""

    return str(item)


def _translate(summary, transcript, target_language='简体中文'):
    client = OpenAI(
        base_url=os.getenv('OPENAI_API_BASE', 'https://generativelanguage.googleapis.com/v1beta/openai/'),
        api_key=os.getenv('GEMINI_API_KEY')
    )

    info = f'This is a video called "{summary["title"]}". {summary["summary"]}.'

    # 句子级上下文（可选）：帮助术语统一/风格一致
    history = []

    # 输出：与 transcript 等长，每个元素对应原 chunk 的译文
    translations = [None] * len(transcript)

    fixed_message = [
        {
            "role": "system",
            "content": (
                f"You are a professional subtitle translator.\n"
                f"{info}\n\n"
                f"Translate subtitles into {target_language}.\n"
                f"Hard requirements:\n"
                f"- Natural, fluent, idiomatic; avoid 'translationese'.\n"
                f"- Concise for subtitles; keep meaning faithful; DO NOT add facts.\n"
                f"- Translate AI 'agent' as '智能体'. RL uses 'Q-Learning' (not Queue Learning).\n"
                f"- Math formulas in plain text; no LaTeX.\n"
                f"- Output ONLY valid JSON, no extra text.\n"
                f"- IMPORTANT: chunks MUST be an array of STRINGS. Do NOT output objects like {{\"text\": \"...\"}}.\n\n"
                f"JSON schema:\n"
                f"{{\"sentence\": \"...\", \"chunks\": [\"...\", \"...\"]}}"
            )
        },
        # 少量 few-shot：固定 JSON 结构 + 字符串 chunks
        {
            "role": "user",
            "content": (
                "Translate into 简体中文. Output ONLY JSON.\n"
                "Input:\n"
                "{\"sentence_text\":\"Knowledge is power.\",\"chunks\":[{\"text\":\"Knowledge is power.\"}]}\n"
                "Return JSON: {\"sentence\":\"...\",\"chunks\":[\"...\"]}"
            )
        },
        {
            "role": "assistant",
            "content": "{\"sentence\":\"知识就是力量。\",\"chunks\":[\"知识就是力量。\"]}"
        }
    ]

    groups = _build_sentence_groups(transcript)

    for sid, items in groups.items():
        indices = [idx for idx, _ in items]
        lines = [line for _, line in items]

        # 优先用 sentence_text（通常更完整/更干净）
        sentence_text = lines[0].get("sentence_text")
        if not sentence_text:
            sentence_text = " ".join([x.get("text", "") for x in lines]).strip()

        chunks_payload = []
        for x in lines:
            chunks_payload.append({
                "chunk_id": x.get("chunk_id"),
                "start": x.get("start"),
                "end": x.get("end"),
                "text": x.get("text", "")
            })

        # LLM 输入：sentence + chunks（带时间方便它分配节奏）
        user_payload = {
            "sentence_id": sid,
            "sentence_text": sentence_text,
            "target_language": target_language,
            "chunks": chunks_payload
        }

        retry_hint = ""
        for retry in range(30):
            messages = fixed_message + history[-20:] + [
                {
                    "role": "user",
                    "content": (
                        f"Task:\n"
                        f"1) Translate sentence_text into {target_language} (subtitle style).\n"
                        f"2) Split the translation into EXACTLY {len(chunks_payload)} chunks, aligned to the input chunks order.\n"
                        f"Rules:\n"
                        f"- Keep chunks readable as subtitles.\n"
                        f"- Return ONLY JSON.\n"
                        f"- IMPORTANT: chunks MUST be array of STRINGS.\n"
                        f"- The output must satisfy: len(chunks) == {len(chunks_payload)}.\n"
                        f"{retry_hint}\n"
                        f"Input JSON:\n{json.dumps(user_payload, ensure_ascii=False)}"
                    )
                }
            ]

            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    timeout=240,
                    extra_body=extra_body
                )

                raw = (response.choices[0].message.content or "").strip()
                obj = _safe_load_json(raw)

                chunk_trans = obj.get("chunks")
                sent_trans = obj.get("sentence", "")

                if not isinstance(chunk_trans, list):
                    raise ValueError("Invalid output: chunks is not a list")

                if len(chunk_trans) != len(chunks_payload):
                    raise ValueError(f"Invalid output: len(chunks)={len(chunk_trans)} expected={len(chunks_payload)}")

                cleaned = []
                for i, t in enumerate(chunk_trans):
                    # ✅ 关键：把 {"text": "..."} 这种情况归一成字符串
                    t = _normalize_chunk_item(t)
                    t = t.replace("\n", "").strip()

                    # 可选：你的校验函数（逐 chunk 校验）
                    ok, t2 = valid_translation(chunks_payload[i]["text"], t)
                    if not ok:
                        raise ValueError(f"Invalid translation chunk[{i}]: {t2}")

                    cleaned.append(t)

                # 回填到原始索引位置
                for j, original_idx in enumerate(indices):
                    translations[original_idx] = cleaned[j]

                # history 只记录句子级，控制 token
                history.append({"role": "user", "content": f'Translate sentence_id={sid}: "{sentence_text}"'})
                history.append({"role": "assistant", "content": json.dumps({"sentence": sent_trans, "chunks": cleaned}, ensure_ascii=False)})

                # 日志
                logger.info(f"[sentence_id={sid}] 原句：{sentence_text}")
                logger.info(f"[sentence_id={sid}] 译句：{sent_trans}")
                for j, c in enumerate(chunks_payload):
                    logger.info(f"  chunk[{j}] 原文：{c['text']}")
                    logger.info(f"  chunk[{j}] 译文：{cleaned[j]}")

                break

            except Exception as e:
                logger.error(e)

                # 你原代码 e == 'Internal Server Error' 永远不会成立（e 是 Exception 对象）
                msg = str(e)
                if "Internal Server Error" in msg:
                    # 失败时切到 OpenAI 官方 base_url（可选策略）
                    client = OpenAI(
                        base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
                        api_key=os.getenv("OPENAI_API_KEY")
                    )

                retry_hint = (
                    "Fix your output strictly:\n"
                    f"- Output ONLY JSON object.\n"
                    f"- chunks MUST be an array of STRINGS (not objects).\n"
                    f"- Ensure len(chunks)=={len(chunks_payload)}.\n"
                    f"- No extra commentary.\n"
                )
                time.sleep(1)

        time.sleep(0.05)

    # 兜底：未填上的直接回退原文，避免 None
    for i, t in enumerate(translations):
        if t is None:
            translations[i] = transcript[i].get("text", "")

    return translations


def translate(folder, target_language='简体中文'):
    if os.path.exists(os.path.join(folder, 'translation.json')):
        logger.info(f'Translation already exists in {folder}')
        return True
    
    info_path = os.path.join(folder, 'download.info.json')
    if not os.path.exists(info_path):
        return False
    # info_path = r'videos\Lex Clips\20231222 Jeff Bezos on fear of death ｜ Lex Fridman Podcast Clips\download.info.json'
    with open(info_path, 'r', encoding='utf-8') as f:
        info = json.load(f)
    info = get_necessary_info(info)
    
    transcript_path = os.path.join(folder, 'transcript.json')
    with open(transcript_path, 'r', encoding='utf-8') as f:
        transcript = json.load(f)
    
    summary_path = os.path.join(folder, 'summary.json')
    if os.path.exists(summary_path):
        summary = json.load(open(summary_path, 'r', encoding='utf-8'))
    else:
        summary = summarize(info, transcript, target_language)
        if summary is None:
            logger.error(f'Failed to summarize {folder}')
            return False
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    translation_path = os.path.join(folder, 'translation.json')
    translation = _translate(summary, transcript, target_language)
    for i, line in enumerate(transcript):
        line['translation'] = translation[i]
    transcript = split_sentences(transcript)
    with open(translation_path, 'w', encoding='utf-8') as f:
        json.dump(transcript, f, indent=2, ensure_ascii=False)
    return True

def translate_all_transcript_under_folder(folder, target_language):
    for root, dirs, files in os.walk(folder):
        if 'transcript.json' in files and 'translation.json' not in files:
            translate(root, target_language)
    return f'Translated all videos under {folder}'

if __name__ == '__main__':
    translate_all_transcript_under_folder(
        r'videos_bestf111/Productive Inside/20250308 Train Your Brain for MAXIMUM DISCIPLINE with The Lotus Method', '简体中文')
