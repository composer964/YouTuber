import subprocess
import time
import json
import os
from bilibili_toolman.bilisession.web import BiliSession
from bilibili_toolman.bilisession.common.submission import Submission
from dotenv import load_dotenv
from loguru import logger
import youdub.tool.TidMatch
# Load environment variables
load_dotenv()


os.environ['http_proxy'] = 'http://127.0.0.1:7890'
os.environ['https_proxy'] = 'http://127.0.0.1:7890'


def get_cookie_param(cookie_str, target_key):
    # 1. 先按分号和空格分割成 ['key1=val1', 'key2=val2']
    # 2. 再按等号分割并存入字典
    cookie_dict = {}
    for item in cookie_str.split(';'):
        item = item.strip()  # 去除首尾空格
        if '=' in item:
            key, value = item.split('=', 1)  # 只分割第一个等号
            cookie_dict[key] = value

    return cookie_dict.get(target_key)


# 测试
# cookie = "buvid3=043B34E4-951A-F846-0624-B2FB2C24A1BD22834infoc; b_nut=1759802222; _uuid=CC81011104-10DB4-114E-D2DE-F5B44732576F45348infoc; "
# result = get_cookie_param(cookie, "buvid3")
# print(f"提取结果: {result}")

def bili_login():
    cookie = os.getenv('COOKIES')
    # SESSDATA = os.getenv('BILI_SESSDATA', default='f8b3985c%2C1784942948%2C2d60f%2A11CjDy1TrQbJoZBLdo54lSOjAzvlcTrQuGDTtto9WHOQkWMQm-yFOvZ3Z4eVPj08MqjdYSVkFqMko4cXZEdnFTdDU4aU5fMEl0NUtLaGtyZm4yMXZlY3BlSW9kYlI3enJrcTBwMWNyZXItelJodVVmOGQ2aEc0T1RlUDdOX3FWTVd1SURqblZoSUhnIIEC')
    SESSDATA = get_cookie_param(cookie, 'SESSDATA')
    # BILI_JCT = os.getenv('BILI_BILI_JCT', default='08a3d72e58e384d3ae534e0673403869')
    BILI_JCT = get_cookie_param(cookie, 'bili_jct')
    try:
        session = BiliSession(f'SESSDATA={SESSDATA};bili_jct={BILI_JCT}')
        session.UPLOAD_CDN = 'ws'
        logger.info(f"bilibili登陆成功。")
        return session
    except Exception as e:
        logger.error(e)
        raise Exception('bilibili登陆失败，请更换SESSDATA和bili_jct。')

def upload_video(folder):
    submission_result_path = os.path.join(folder, 'bilibili.json')
    if os.path.exists(submission_result_path):
        with open(submission_result_path, 'r', encoding='utf-8') as f:
            submission_result = json.load(f)
        if submission_result['results'][0]['code'] == 0:
            logger.info('Video already uploaded.')
            return True
        
    video_path = os.path.join(folder, 'video.mp4')
    cover_path = os.path.join(folder, 'video.png')

    # Load summary data
    with open(os.path.join(folder, 'summary.json'), 'r', encoding='utf-8') as f:
        summary = json.load(f)
    summary['title'] = summary['title'].replace('视频标题：', '').strip()
    summary['summary'] = summary['summary'].replace(
        '视频摘要：', '').replace('视频简介：', '').strip()
    tags = summary.get('tags', [])
    if not isinstance(tags, list):
        tags = []
    title = summary["title"]
    # with open(os.path.join(folder, 'download.info.json'), 'r', encoding='utf-8') as f:
    #     data = json.load(f)
    # title_English = data['title']
    # webpage_url = data['webpage_url']
    description = summary['summary']
    session = bili_login()
    # time.sleep(5)
    
    # Submit the submission
    for retry in range(5):
        try:
            # Upload video and get endpoint
            video_endpoint, _ = session.UploadVideo(video_path)

            # Create a submission object
            submission = Submission(
                title=title,
                desc=description
            )

            # Add video to submission
            submission.videos.append(
                Submission(
                    title=title,
                    video_endpoint=video_endpoint
                )
            )

            # Upload and set cover
            # cover = session.UploadCover(cover_path)
            submission.cover_url = session.UploadCover(cover_path)

            # Set additional properties as needed
            # For example, setting source, tags, and thread
            # submission.source = 'https://source_url.com'
            # submission.tags.append('Tag1')
            # submission.tags.append('Tag2')
            tags = tags
            for tag in tags[:12]:
                if len(tag) > 20:
                    tag = tag[:20]
                submission.tags.append(tag)
            selector = youdub.tool.TidMatch.TidSelector1
            selector_ = selector.rank(tags)
            tid = selector_[0][0].tid
            submission.thread = tid # 科普 201, 科技;  运动	163
            logger.info(f"submission.thread  is {selector_}")
            # submission.thread = 163  # 科普 201, 科技;  运动	163

            # submission.copyright = submission.COPYRIGHT_ORIGINAL
            submission.copyright = submission.COPYRIGHT_ORIGINAL
            # submission.source = webpage_url
            response = session.SubmitSubmission(submission, seperate_parts=False)
            if response['results'][0]['code'] != 0:
                logger.error(response)
                raise Exception(response)
            logger.info(f"Submission successful: {response}")
            with open(os.path.join(folder, 'bilibili.json'), 'w', encoding='utf-8') as f:
                json.dump(response, f, ensure_ascii=False, indent=4)
            return True
        except KeyError as e:
            logger.warning(f"UploadVideo 返回非 OK 结构，准备重试: {e}")
            time.sleep(6)
            session = bili_login()
        except Exception as e:
            logger.exception(e)
            time.sleep(3)
            session = bili_login()
    raise Exception('上传失败')

def upload_all_videos_under_folder(folder):
    for dir, _, files in os.walk(folder):
        if 'video.mp4' in files:
            upload_video(dir)
    return f'All videos under {folder} uploaded.'


def  main(folder):

    # folder = r'youdub/videos_bestf111/Productive Inside/20250308 Train Your Brain for MAXIMUM DISCIPLINE with The Lotus Method'
    upload_all_videos_under_folder(folder)


if __name__ == '__main__':
    
    # Example usage
    # folder = r'F:\YouDub-webui\videos\DigiDigger\20200824 How do non-euclidean games work Bitwise'
    folder = r'youdub/videos1/Ironvayne/20251013 Doing 50 Squats Every Day what Happens'
    upload_all_videos_under_folder(folder)