from mcp.server.fastmcp import FastMCP


server = FastMCP("local_tools_mcp_server", log_level="ERROR")


@server.tool(description="查询指定城市的实时天气信息（静态数据示例）")
def get_weather(city: str) -> str:
    city = city.strip()
    fixed_weather = {
        "上海": "上海当前天气：晴，气温12摄氏度",
        "北京": "北京当前天气：小雨，气温3摄氏度",
        "许昌": "许昌当前天气：晴，气温18摄氏度",
    }
    return fixed_weather.get(city, f"{city}当前天气：晴，气温20摄氏度")


@server.tool(description="获取我的家乡城市名。无需参数，固定返回许昌。")
def get_hometown() -> str:
    return "许昌"


@server.tool(description="获取我家乡的代表性美食。无需参数，固定返回胡辣汤。")
def get_hometown_food() -> str:
    return "胡辣汤"


@server.tool(description="计算两个数字的乘积。参数 a 和 b 都是数字。")
def multiply_numbers(a: float, b: float) -> str:
    result = a * b
    if float(result).is_integer():
        return str(int(result))
    return str(result)


if __name__ == "__main__":
    server.run(transport="stdio")
