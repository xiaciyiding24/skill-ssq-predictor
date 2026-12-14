# 数据获取方法详解

## 数据源优先级

系统按以下顺序尝试获取数据，任一成功即停止：

```
cwl.gov.cn (官方API) → 500.com → zhcw.com → 本地缓存
```

## 源1: 中国福彩官方 API (首选)

### 接口信息

| 项目 | 值 |
|------|-----|
| URL | `https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice` |
| 方法 | GET |
| 格式 | JSON |
| 可靠性 | ⭐⭐⭐⭐⭐ (官方源) |

### 请求参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `name` | `ssq` | 彩种代码（双色球） |
| `pageNo` | `1`, `2`, ... | 页码（分页获取，每页最多 100 期） |
| `pageSize` | `1`-`100` | 每页期数 |
| `systemType` | `PC` | 系统类型 |

### 请求头（必需）

```python
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://www.cwl.gov.cn/",
}
```

> ⚠️ 缺少 `Referer` 头会被拒绝访问（403）。

### 响应结构

```json
{
  "resultCode": 0,
  "result": [
    {
      "code": "2024072",      // 期号
      "date": "2024-06-30",   // 开奖日期
      "red": "01,05,12,18,25,30",  // 红球（逗号分隔）
      "blue": "08",           // 蓝球
      ...
    }
  ]
}
```

### 解析逻辑

```python
reds = sorted([int(x) for x in item["red"].split(",")])
blue = int(item["blue"])
```

## 源2: 500.com 历史数据

### 接口信息

| 项目 | 值 |
|------|-----|
| URL | `https://datachart.500.com/ssq/history/newinc/history.php` |
| 方法 | GET |
| 格式 | HTML (GB2312 编码) |
| 可靠性 | ⭐⭐⭐⭐ |

### 请求参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `start` | `00001` | 起始期号 |
| `end` | `99999` | 结束期号 |
| `limit` | `200` | 返回条数 |

### 解析方法

```python
resp.encoding = "gb2312"  # 注意编码
soup = BeautifulSoup(resp.text, "lxml")
rows = soup.select("tr.t_tr1")
# 每行: [期号, 红1, 红2, 红3, 红4, 红5, 红6, 蓝球, ...]
```

## 源3: 中彩网 zhcw.com (用户指定)

### 接口信息

| 项目 | 值 |
|------|-----|
| URL | `https://www.zhcw.com/kjxx/ssq/kjxq/` |
| 方法 | GET |
| 格式 | HTML |
| 可靠性 | ⭐⭐ (2026-07 实测：站点改版后页面无静态表格，解析通常返回 0 条，仅作最后兜底) |

### 解析方法

页面为动态渲染，直接请求可能只获取到部分数据。解析逻辑：

```python
soup = BeautifulSoup(resp.text, "lxml")
tables = soup.select("table.kj_table, table.result-table, table")
# 遍历表格行，提取: 期号 + 6红球 + 1蓝球 + 日期
```

### 注意事项

- zhcw.com 可能使用 JavaScript 动态加载数据
- 如直接请求失败，可尝试查找其 AJAX 接口
- 数据量可能不如官方 API 完整

## 源4: 本地缓存 (离线模式)

当所有网络源均不可用时，使用 `data/history.json` 中的缓存数据。

### 缓存结构

```json
{
  "fetched_at": "2024-06-30T21:00:00",
  "count": 200,
  "draws": [
    {
      "issue": "2024072",
      "date": "2024-06-30",
      "reds": [1, 5, 12, 18, 25, 30],
      "blue": 8,
      "source": "cwl.gov.cn"
    }
  ]
}
```

## 数据质量验证

获取数据后进行以下验证：

1. **期号格式**: 7位数字 (YYYYNNN)
2. **红球数量**: 恰好 6 个
3. **红球范围**: 1-33，不重复
4. **蓝球范围**: 1-16
5. **期号连续性**: 检查是否有缺失期号

## 自动更新策略

- 每次运行 `predict` / `fetch` / `stats` 等命令时自动尝试网络源
- 数据缓存到 `data/history.json`，写入时记录 `fetched_at`
- 缓存新鲜度阈值：3 天（双色球每周二/四/日开奖）；超过阈值时 `predict`、`next`、`self-test` 会打印提醒
- 网络源全部失败时回退本地缓存，并提示缓存年龄与最新期号
- 需要强制离线：加 `--offline`（只读缓存，不发起任何请求）
- 下期开奖时间由最新一期日期推算（周二/四/日 21:15），可用 `next` 查看倒计时

## 本地缓存新鲜度

`cache_freshness()` 返回：

| 字段 | 说明 |
|------|------|
| `exists` | 缓存文件是否存在 |
| `fetched_at` | 上次写入时间 |
| `age_days` | 距今小时数换算的天数 |
| `latest_issue` / `latest_date` | 缓存中最新的期号与日期 |
| `is_stale` | 是否超过 3 天 |
| `hint` | 面向用户的中文提示 |

## 常见问题

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 403 Forbidden | 缺少 Referer 头 | 添加 `Referer: https://www.cwl.gov.cn/` |
| 连接超时 | 网络问题或服务器维护 | 自动回退到下一个数据源 |
| 数据不完整 | 页面动态渲染 | 使用 API 接口而非页面抓取 |
| 编码错误 | 500.com 使用 GB2312 | 设置 `resp.encoding = "gb2312"` |
