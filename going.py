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
cookie = "buvid3=043B34E4-951A-F846-0624-B2FB2C24A1BD22834infoc; b_nut=1759802222; _uuid=CC81011104-10DB4-114E-D2DE-F5B44732576F45348infoc; "
result = get_cookie_param(cookie, "buvid3")
print(f"提取结果: {result}")