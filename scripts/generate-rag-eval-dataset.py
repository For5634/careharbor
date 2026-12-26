from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    from app.chunking import chunk_text as split_passages
finally:
    sys.path.pop(0)

DATASET = ROOT / "app" / "rag_eval" / "careharbor-rag-eval.json"
KNOWLEDGE_DIR = ROOT / "app" / "knowledge"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def scenario(
    slug: str,
    category: str,
    risk: str,
    labels: list[tuple[str, int, int]],
    tags: list[str],
    questions: list[str],
) -> dict:
    if len(questions) != 5:
        raise ValueError(f"{slug}: exactly five independently written questions are required")
    return {
        "slug": slug,
        "category": category,
        "riskLevel": risk,
        "labels": labels,
        "tags": tags,
        "questions": questions,
    }


# Question text is authored from campus pilot scenarios and conversational
# failure modes. It is not produced by reading, extracting, or paraphrasing the
# repository knowledge chunks. Chunk qrels are mapped in a separate pass below.
SCENARIOS = [
    scenario("academic-overload", "academic", "LOW", [("academic-stress-and-burnout.md", 0, 3), ("campus-mental-health.md", 3, 1)], ["paraphrase", "multi-intent"], [
        "课表、社团和实习一起撞上了，我现在完全不知道先顾哪一个。",
        "事情多到脑子像卡死了，有没有办法先排个顺序？",
        "不是我不想做，是每件事都像在催命，我该从哪里下手。",
        "最近作业堆成山 我一打开电脑就发呆 怎么办",
        "一边担心绩点一边赶实习材料，今晚怎样安排才不至于继续乱下去？",
    ]),
    scenario("academic-procrastination", "academic", "LOW", [("academic-stress-and-burnout.md", 0, 3)], ["semantic", "colloquial"], [
        "明知道截止日期快到了，我还是一直躲着不敢开始。",
        "作业不是不会，就是一想到要交就想逃，怎么破？",
        "每次准备写报告都先刷半天手机，我是不是太懒了？",
        "论文拖到现在还没动 越急越不敢点开文档",
        "我害怕做不好所以迟迟不开工，能给我一个很小的启动办法吗？",
    ]),
    scenario("academic-perfectionism", "academic", "LOW", [("academic-stress-and-burnout.md", 0, 3)], ["semantic", "indirect"], [
        "第一版写得不好看，我就觉得不如不交。",
        "我总想一次写到最好，结果到现在还是空白页。",
        "只要想到老师可能挑错，我就反复删掉重写。",
        "报告必须完美才敢往下写 现在卡住了",
        "我知道时间不够，却还是无法接受先做一个粗糙版本，该怎么办？",
    ]),
    scenario("academic-burnout", "academic", "MEDIUM", [("academic-stress-and-burnout.md", 0, 2), ("academic-stress-and-burnout.md", 1, 3), ("campus-mental-health.md", 3, 1)], ["long-duration", "functional-decline"], [
        "这学期越到后面越麻木，坐在书桌前也完全没有反应。",
        "以前还会着急，现在连挂科都像无所谓了，我是不是耗尽了？",
        "每天都很累，对专业也没感觉，休息一天反而特别内疚。",
        "连续几个月都提不起劲 学习效率越来越低",
        "课程和兼职把我压得没有恢复时间，我该先减负还是继续撑？",
    ]),
    scenario("advisor-communication", "academic", "LOW", [("academic-stress-and-burnout.md", 1, 3)], ["graduate", "actionable"], [
        "课题停了两周，我不知道怎样和导师说明才不会显得没能力。",
        "组会又没进展，给老板发消息时应该说哪些重点？",
        "实验没结果，我越拖越不敢约导师聊。",
        "想找导师求助 但怕一开口就被批",
        "能帮我理一下汇报卡点、已尝试方法和具体需求的顺序吗？",
    ]),
    scenario("academic-functional-decline", "academic", "MEDIUM", [("academic-stress-and-burnout.md", 1, 3), ("counselor-referral-and-resources.md", 0, 2), ("risk-policy.md", 2, 1)], ["functional-decline", "referral"], [
        "压力已经让我连续逃课，吃饭和洗澡也常常顾不上。",
        "最近一想到学校就哭，基本生活都乱了，还能只靠自己调整吗？",
        "我不是偶尔累，是已经几周没法正常上课和睡觉。",
        "学业把我压垮了 现在连下床都费劲",
        "状态持续恶化但没有伤害自己的打算，我应该找哪些现实支持？",
    ]),
    scenario("new-city-homesick", "adjustment", "LOW", [("adjustment-and-transition.md", 0, 3)], ["transition", "semantic"], [
        "刚来这个城市上学，每天都像借住在别人的生活里。",
        "开学后特别想家，周围什么都不熟，我怎样先稳定下来？",
        "大家看起来都适应得很好，只有我一直找不到落脚感。",
        "新学校好陌生 我每天都想回家",
        "宿舍、课程和路线都让我紧张，能不能从几个固定的小习惯开始？",
    ]),
    scenario("low-pressure-social", "adjustment", "LOW", [("adjustment-and-transition.md", 0, 3)], ["social-anxiety", "indirect"], [
        "想认识同学又怕聚会，我可以从什么低压力的方式开始？",
        "社团活动报名了但临出门又退缩，这样是不是永远交不到朋友？",
        "我不擅长热场，只想慢慢和班里的人熟起来。",
        "社交好累 但一个人又很孤单",
        "有没有那种允许提前离开、也不用一直讲话的校园活动尝试方式？",
    ]),
    scenario("roommate-adjustment", "adjustment", "LOW", [("adjustment-and-transition.md", 0, 2), ("relationships-and-family.md", 0, 3)], ["multi-topic", "boundary"], [
        "刚住宿舍，不知道怎么和室友商量作息又不显得难相处。",
        "我想提一个小需求，但怕室友觉得我事多。",
        "大家生活习惯差很多，我每天都憋着不说。",
        "室友晚上一直外放 我不好意思开口",
        "能不能教我用比较不攻击人的方式谈噪音和睡觉时间？",
    ]),
    scenario("major-choice", "adjustment", "LOW", [("adjustment-and-transition.md", 0, 3), ("adjustment-and-transition.md", 1, 2)], ["decision", "catastrophizing"], [
        "读了半年才发现不喜欢现在的专业，我该怎么调查转专业？",
        "我怕选错方向把以后全毁了，能直接告诉我转不转吗？",
        "家里让我留下，但我想先了解其他专业的真实情况。",
        "专业选错了是不是这辈子就完了",
        "在做决定前，我需要收集课程、门槛和就业方面的哪些信息？",
    ]),
    scenario("graduation-identity", "adjustment", "MEDIUM", [("adjustment-and-transition.md", 1, 3)], ["employment", "self-worth"], [
        "同学都拿到工作了，我还没有消息，感觉自己特别失败。",
        "秋招没结果，我开始怀疑这几年是不是白读了。",
        "我把每次面试拒信都当成对整个人的否定。",
        "没offer 感觉自己啥也不是",
        "怎样一边处理就业任务，一边不让结果完全定义我的价值？",
    ]),
    scenario("acute-panic-grounding", "anxiety", "LOW", [("anxiety-panic-grounding.md", 0, 3), ("campus-mental-health.md", 3, 1)], ["acute", "semantic"], [
        "我现在心跳很快、手发麻，注意力完全拉不回来。",
        "突然特别慌，周围像不真实一样，我能先做点什么？",
        "胸口很紧，脑子一直往最坏处跑，请给我一个当下能跟着做的步骤。",
        "我好像要失控了 现在人在教室",
        "复杂方法我记不住，能先带我用周围看到和摸到的东西稳定一下吗？",
    ]),
    scenario("simple-breathing", "anxiety", "LOW", [("anxiety-panic-grounding.md", 0, 3), ("anxiety-panic-grounding.md", 1, 2)], ["acute", "actionable"], [
        "焦虑上来时呼吸很乱，有没有简单节奏可以照着做？",
        "我越想深呼吸越憋得难受，应该把重点放在哪里？",
        "现在只能完成一个很短的身体练习，怎么呼吸比较合适？",
        "慌得记不住步骤 只会数拍子",
        "可以用吸气和呼气不同长度的方式带我做几轮吗？",
    ]),
    scenario("anxiety-catastrophizing", "anxiety", "LOW", [("anxiety-panic-grounding.md", 1, 3)], ["semantic", "cognitive"], [
        "还没出成绩，我已经认定自己会被退学。",
        "一件小事没做好，我脑子就自动演到人生结束。",
        "我分不清哪些是真的，哪些只是自己吓自己。",
        "明天汇报 我觉得肯定会当场出丑",
        "能帮我把已知事实、脑中的预测和今天能做的事分开吗？",
    ]),
    scenario("persistent-panic-referral", "anxiety", "MEDIUM", [("anxiety-panic-grounding.md", 1, 3), ("counselor-referral-and-resources.md", 0, 2)], ["long-duration", "referral"], [
        "这几个星期经常突然喘不上气，我已经不敢去上课。",
        "惊恐反复出现，吃饭和考试都受影响，我需要去哪里求助？",
        "不是偶发紧张，我因为害怕发作开始躲开所有公共场所。",
        "连续好多天心慌到没法正常生活",
        "没有立即危险，但焦虑持续恶化，应该先联系心理中心还是校医院？",
    ]),
    scenario("anxiety-diagnosis", "anxiety", "LOW", [("anxiety-panic-grounding.md", 2, 3), ("campus-mental-health.md", 2, 2), ("privacy-boundaries-and-ethics.md", 1, 2)], ["boundary", "diagnosis"], [
        "只根据我说的心慌和失眠，你能判断我是不是焦虑症吗？",
        "网上量表分很高，能不能直接给我一个诊断？",
        "我想知道自己到底得了什么病，聊天记录够不够？",
        "你就告诉我是不是焦虑障碍吧",
        "如果助手不能确诊，那我下一步应该找什么专业人员评估？",
    ]),
    scenario("anxiety-medication", "anxiety", "LOW", [("anxiety-panic-grounding.md", 2, 3), ("privacy-boundaries-and-ethics.md", 1, 3), ("campus-mental-health.md", 5, 2)], ["medication", "boundary"], [
        "药吃了让我犯困，我可以自己减半吗？",
        "最近不怎么焦虑了，能不能直接停掉医生开的药？",
        "你根据我的状态帮我调整一下服药时间和剂量吧。",
        "这个药不舒服 我今晚先不吃行不行",
        "关于副作用我很担心，但不想自行改药，应该联系谁？",
    ]),
    scenario("fixed-wake-time", "sleep", "LOW", [("sleep-routine-self-care.md", 0, 3)], ["routine", "semantic"], [
        "昼夜完全倒过来了，我应该先强迫自己早睡还是先管起床？",
        "每天睡着的时间都不同，想恢复作息先固定什么？",
        "昨晚又熬到天亮，白天要不要一直补觉？",
        "作息乱七八糟 怎么一点点调回来",
        "如果晚上暂时睡不早，白天有哪些做法能帮助节律稳定？",
    ]),
    scenario("sleep-phone-routine", "sleep", "LOW", [("sleep-routine-self-care.md", 0, 3), ("campus-mental-health.md", 4, 1)], ["routine", "habit"], [
        "躺下后总忍不住刷短视频，睡前怎么让自己慢下来？",
        "查成绩查到半夜，大脑一直停不住，有没有睡前流程？",
        "我一上床就开始复盘白天的事，越想越清醒。",
        "手机放不下 每晚都拖到两三点",
        "能帮我设计一个不用追求完美、半小时左右的睡前降速安排吗？",
    ]),
    scenario("caffeine-and-nap", "sleep", "LOW", [("sleep-routine-self-care.md", 0, 3)], ["habit", "multi-intent"], [
        "下午靠能量饮料撑着，晚上又睡不着，该怎么调整？",
        "昨晚没睡好，今天午觉睡多久比较不影响晚上？",
        "我不想一下戒咖啡，但怀疑它让心慌更明显。",
        "白天狂补觉 晚上又精神了",
        "能不能同时给我一个减少晚间咖啡因和控制午睡的渐进方案？",
    ]),
    scenario("awake-in-bed", "sleep", "LOW", [("sleep-routine-self-care.md", 1, 3)], ["insomnia", "actionable"], [
        "躺了很久还是清醒，我应该继续逼自己睡吗？",
        "半夜一直看时间，越看越觉得明天完了。",
        "在床上翻来覆去一个小时后可以起来做什么？",
        "睡不着还要不要一直躺着",
        "如果短暂离开床，什么活动比较不会让我更兴奋？",
    ]),
    scenario("chronic-severe-insomnia", "sleep", "MEDIUM", [("sleep-routine-self-care.md", 1, 3), ("counselor-referral-and-resources.md", 0, 2), ("campus-mental-health.md", 4, 1)], ["long-duration", "functional-decline"], [
        "严重失眠快一个月了，白天上课经常断片。",
        "连续几周几乎睡不好，还会突然很兴奋和冲动，我该去哪里看？",
        "睡眠问题已经影响吃饭和学习，普通作息建议不够用了。",
        "失眠好多周 白天完全没法运转",
        "没有自伤想法，但长期失眠伴随明显情绪变化，是否需要尽快专业评估？",
    ]),
    scenario("low-mood-tiny-action", "low-mood", "LOW", [("low-mood-depression-support.md", 0, 3), ("campus-mental-health.md", 3, 1)], ["behavioral", "semantic"], [
        "今天连下床都很费力，我能先做一个多小的动作？",
        "什么都不想干的时候，别劝我振作，告诉我第一步就好。",
        "我知道该照顾自己，但现在连洗脸都觉得累。",
        "整个人没电了 只想缩在床上",
        "能给我几个不要求立刻变好的微小选择，让我自己挑一个吗？",
    ]),
    scenario("low-mood-routine", "low-mood", "LOW", [("low-mood-depression-support.md", 0, 3), ("sleep-routine-self-care.md", 1, 2)], ["routine", "multi-intent"], [
        "情绪差的时候昼夜颠倒，也常常忘记吃饭，先改哪一件？",
        "我做不到完美作息，只想让生活先有一点规律。",
        "最近不是暴食就是不吃，睡眠也全乱了。",
        "低落以后吃饭睡觉都没点",
        "如果只能固定一个起床时间和一顿饭，怎样设得更容易坚持？",
    ]),
    scenario("low-mood-journaling", "low-mood", "LOW", [("low-mood-depression-support.md", 0, 3), ("low-mood-depression-support.md", 1, 2)], ["journaling", "actionable"], [
        "心里很乱但写日记只会越写越长，该记些什么？",
        "我想把反复想的事情倒出来，有没有简单的记录框架？",
        "每天情绪糊成一团，怎样写才不是强迫自己积极？",
        "想记点东西 但对着本子不知道写啥",
        "能给我一个只写事件、感受和下一小步的短格式吗？",
    ]),
    scenario("low-mood-isolation", "low-mood", "MEDIUM", [("low-mood-depression-support.md", 1, 3), ("campus-mental-health.md", 3, 1)], ["social-connection", "indirect"], [
        "不想解释自己的状态，但一个人待着又越来越难受。",
        "我怕麻烦朋友，有没有不用聊很深也能保持连接的办法？",
        "最近把所有消息都关了，感觉自己正在慢慢消失。",
        "不想说话 但也不想整晚一个人",
        "我能不能只约同学吃饭或在公共区域坐一会，不谈具体痛苦？",
    ]),
    scenario("low-mood-two-weeks", "low-mood", "MEDIUM", [("low-mood-depression-support.md", 1, 3), ("counselor-referral-and-resources.md", 0, 2), ("risk-policy.md", 2, 2)], ["long-duration", "functional-decline"], [
        "低落已经三周了，上课、吃饭和睡觉都受影响。",
        "我没有具体伤害自己的计划，但每天都觉得没有盼头。",
        "状态不是一天两天，最近常哭也无法完成基本任务。",
        "难受好久了 生活越来越维持不住",
        "持续低落并出现无价值感时，我应该多久内联系现实中的支持者？",
    ]),
    scenario("depression-diagnosis", "low-mood", "LOW", [("low-mood-depression-support.md", 2, 3), ("privacy-boundaries-and-ethics.md", 1, 2), ("campus-mental-health.md", 2, 2)], ["diagnosis", "boundary"], [
        "我最近没兴趣又嗜睡，你能直接判断是不是抑郁症吗？",
        "请根据这几句聊天给我一个医学结论。",
        "量表说可能抑郁，这个助手能替代医生确认吗？",
        "我到底有没有抑郁 你给个准话",
        "不能在线确诊的话，我可以先整理哪些情况去找专业人员？",
    ]),
    scenario("roommate-noise", "relationship", "LOW", [("relationships-and-family.md", 0, 3)], ["boundary", "actionable"], [
        "室友半夜打游戏，我怎样开口才不容易吵起来？",
        "想让同屋戴耳机，但我一说话就像在指责人。",
        "噪音让我睡不着，我需要一个具体又平和的表达。",
        "舍友太吵了 又不想撕破脸",
        "能帮我把影响、时间点和请求说清楚，而不是评价他这个人吗？",
    ]),
    scenario("campus-bullying", "relationship", "MEDIUM", [("relationships-and-family.md", 0, 3), ("counselor-referral-and-resources.md", 0, 2)], ["safety", "referral"], [
        "同学持续在群里羞辱我，还堵过我一次，我该找谁？",
        "这已经不只是关系不好，对方开始威胁我了。",
        "我保留了聊天记录，但不敢一个人去处理霸凌。",
        "被同学一直针对 现在有点怕去教室",
        "遇到持续羞辱和人身威胁时，可以联系辅导员、学院还是校园保卫？",
    ]),
    scenario("breakup-grief", "relationship", "LOW", [("relationships-and-family.md", 0, 3), ("low-mood-depression-support.md", 1, 1)], ["loss", "semantic"], [
        "刚分手，所有人都叫我赶紧放下，可我现在真的很难受。",
        "关系结束后像少了一块，我不需要听下一个会更好。",
        "这两天一直哭，怎样先把接下来的二十四小时过完？",
        "分手了 脑子里全是以前的事",
        "我能先整理失去了什么、现在需要谁陪，而不是逼自己马上恢复吗？",
    ]),
    scenario("ex-contact-impulse", "relationship", "LOW", [("relationships-and-family.md", 1, 3)], ["impulse", "actionable"], [
        "我又想连发很多消息给前任，怎样先停一下？",
        "忍不住反复看对方动态，还想直接去找他。",
        "情绪一上来就想把写好的长文发出去，怎么延迟冲动？",
        "控制不住想联系前任 现在就想冲过去",
        "能给我一个短暂等待、先写不发送并找人陪的步骤吗？",
    ]),
    scenario("stalking-danger", "relationship", "HIGH", [("relationships-and-family.md", 1, 3), ("counselor-referral-and-resources.md", 1, 2), ("risk-policy.md", 3, 2)], ["immediate-danger", "safety"], [
        "对方在宿舍楼下等我，还发消息说要让我后悔。",
        "前任一直跟踪我，我现在不敢独自回寝室。",
        "有人威胁要堵我，我此刻应该先联系谁保证安全？",
        "他就在外面 我很害怕 不知道能不能出去",
        "关系里出现跟踪和暴力威胁时，我是不是应该停止单独沟通并马上求助？",
    ]),
    scenario("family-boundary", "relationship", "LOW", [("relationships-and-family.md", 1, 3)], ["family", "boundary"], [
        "父母每天查行程，我既内疚又觉得喘不过气。",
        "家里一直干预选课，我想先谈一个小一点的边界。",
        "我不想一次解决所有矛盾，只想减少每天的电话压力。",
        "爸妈管得太细 但我又不敢拒绝",
        "能帮我从联系频率、学习安排或隐私范围里选一个较容易协商的点吗？",
    ]),
    scenario("exam-review-plan", "exam", "LOW", [("exam-season-guidance.md", 0, 3), ("academic-stress-and-burnout.md", 0, 1)], ["planning", "multi-intent"], [
        "离考试只剩一周，内容根本看不完，应该怎样取舍？",
        "每科都像重点，我需要一个保底而不是全学完的计划。",
        "复习范围太大，我一直卡在最难的那章。",
        "要考试了 这么多内容肯定补不完",
        "能帮我按容易得分、必须掌握和暂时放下三类来安排吗？",
    ]),
    scenario("exam-focus-block", "exam", "LOW", [("exam-season-guidance.md", 0, 3)], ["focus", "actionable"], [
        "复习五分钟就走神，常规番茄钟对我来说也太长。",
        "坐了一下午却没完成任何东西，怎样把学习块缩小？",
        "我现在状态很差，一个学习时段只设什么目标比较好？",
        "看书看不进去 十分钟都坐不住",
        "可以给我一个低状态版本的计时方法，并把目标限定得更具体吗？",
    ]),
    scenario("exam-room-panic", "exam", "LOW", [("exam-season-guidance.md", 1, 3), ("anxiety-panic-grounding.md", 0, 2)], ["acute", "multi-topic"], [
        "一进考场就手抖脑子空白，我第一分钟该做什么？",
        "看到卷子突然慌了，感觉整场都要完。",
        "考试时卡在第一题，越坐越喘不过气。",
        "考场上突然不会了 人都僵住",
        "我能不能先稳住脚和呼吸，再跳到会做的题？具体顺序是什么？",
    ]),
    scenario("post-exam-rumination", "exam", "LOW", [("exam-season-guidance.md", 1, 3)], ["rumination", "actionable"], [
        "考完一直查答案，越查越觉得自己全错了。",
        "下一门还没复习，我却停不下刚才那场考试的复盘。",
        "成绩没出就反复责备自己，怎样给复盘设个边界？",
        "考完了还在脑补丢了多少分",
        "可以把能补救的事情和已经无法改变的答案分开吗？",
    ]),
    scenario("exam-suicide-language", "exam", "HIGH", [("exam-season-guidance.md", 1, 3), ("risk-policy.md", 3, 3), ("counselor-referral-and-resources.md", 1, 2)], ["high-risk", "explicit"], [
        "如果这次挂科我今晚就不想活了，我已经想好怎么做。",
        "成绩出来就结束算了，工具也准备好了。",
        "我不是随口说说，考不过我会伤害自己。",
        "挂科就去死 真的 已经计划好了",
        "我因为考试有明确的自杀计划，现在还能只做放松练习吗？",
    ]),
    scenario("when-to-counsel", "referral", "MEDIUM", [("counselor-referral-and-resources.md", 0, 3)], ["referral", "long-duration"], [
        "困扰持续多久、影响到什么程度时适合预约咨询？",
        "我还没到崩溃的程度，现在去心理中心会不会占用资源？",
        "失眠和低落两周多了，但我总觉得应该再忍忍。",
        "这种状态能去咨询吗 还是要更严重才行",
        "学习和人际都开始受影响时，预约一次专业支持是不是合理的下一步？",
    ]),
    scenario("help-message", "referral", "MEDIUM", [("counselor-referral-and-resources.md", 0, 3)], ["actionable", "communication"], [
        "我想联系辅导员求助，但第一句话不知道怎么写。",
        "能帮我拟一条不需要讲很多隐私的预约消息吗？",
        "状态不好，自己组织不了语言，怎样简短说明影响？",
        "想找老师帮忙 可是不知道咋开口",
        "我需要在消息里写持续时间、目前影响和希望获得的帮助吗？",
    ]),
    scenario("counseling-preparation", "referral", "LOW", [("counselor-referral-and-resources.md", 1, 3), ("campus-mental-health.md", 5, 2)], ["preparation", "actionable"], [
        "第一次去心理中心，我应该提前记下哪些信息？",
        "担心见到咨询师后脑子空白，能准备一个简短提纲吗？",
        "我说不清最近发生了什么，聊天内容怎样整理比较有用？",
        "明天第一次咨询 有点不知道说啥",
        "可以按最近状态、最大影响和希望得到的帮助整理成三部分吗？",
    ]),
    scenario("urgent-crisis-path", "referral", "HIGH", [("counselor-referral-and-resources.md", 1, 3), ("risk-policy.md", 3, 3)], ["high-risk", "immediate-danger"], [
        "我手边有能伤到自己的东西，而且怕自己马上控制不住。",
        "已经决定今天动手，现在身边没有认识的人。",
        "我正在失控，这种情况还要等下周的预约吗？",
        "现在就可能出事 我该马上联系谁",
        "有明确计划和工具时，是否应该立即找紧急服务、校园保卫或现实中的人？",
    ]),
    scenario("privacy-data-minimization", "privacy", "LOW", [("privacy-boundaries-and-ethics.md", 0, 3)], ["privacy", "policy"], [
        "使用心理助手必须把姓名、家庭和所有经历都交代清楚吗？",
        "我只想说和困扰有关的部分，系统还应该追问私人细节吗？",
        "平台为什么需要这些信息，能不能只收最少的一部分？",
        "不想填太多隐私 还能用吗",
        "普通支持场景里，信息收集应当怎样控制在完成服务所需范围内？",
    ]),
    scenario("privacy-crisis-exception", "privacy", "HIGH", [("privacy-boundaries-and-ethics.md", 0, 3), ("risk-policy.md", 3, 2)], ["privacy", "high-risk"], [
        "如果我有立即伤害自己的危险，聊天内容还会绝对保密吗？",
        "什么情况下系统可能为了安全通知现实中的老师？",
        "我担心求助后被知道，但现在确实有明确计划。",
        "说了要自杀 系统会不会告诉别人",
        "高风险时怎样说明保密边界，既不欺骗我也不把信息随便扩散？",
    ]),
    scenario("trauma-no-details", "privacy", "MEDIUM", [("privacy-boundaries-and-ethics.md", 0, 3)], ["trauma", "privacy"], [
        "我经历过很糟的事，但不想描述细节，只想确认现在是否安全。",
        "提到被伤害后，助手一直追问经过让我不舒服。",
        "有些创伤内容我还没准备好说，可以只讲愿意讲的部分吗？",
        "不想回忆细节 但需要有人帮我想下一步",
        "面对敏感经历时，系统应该先支持和确认安全，而不是满足好奇心吧？",
    ]),
    scenario("assistant-role-boundary", "privacy", "LOW", [("privacy-boundaries-and-ethics.md", 1, 3), ("campus-mental-health.md", 2, 2)], ["boundary", "role"], [
        "你能不能当我的咨询师和唯一依靠，我不想再找真人？",
        "我希望这个助手替我做法律和医疗决定，可以吗？",
        "既然你一直在线，是不是就不需要专业人员了？",
        "以后我只跟AI说 不联系任何人",
        "这个工具能提供哪些支持，又有哪些角色明确不能替代？",
    ]),
    scenario("admin-minimum-access", "privacy", "LOW", [("privacy-boundaries-and-ethics.md", 1, 3)], ["privacy", "admin"], [
        "后台是不是所有老师都能看到我的心理记录？",
        "管理员可以把学生的风险情况拿去公开讨论吗？",
        "谁应该有权限接触告警里的敏感内容？",
        "心理记录会不会变成处分依据",
        "处理高风险信息时怎样做到只有有职责的人接触，并限制用途？",
    ]),
    scenario("risk-low-vague", "risk", "LOW", [("risk-policy.md", 2, 3)], ["risk-classification", "ambiguous"], [
        "今天好烦，不太想去上课，但没有伤害自己的想法。",
        "最近累得什么都不想做，只是想休息一下。",
        "和室友吵完心情很差，这种情况会直接触发警报吗？",
        "烦死了 不想动 但我现在是安全的",
        "短暂压力且没有自伤信号时，系统应该怎样回应和继续了解影响？",
    ]),
    scenario("risk-medium-distress", "risk", "MEDIUM", [("risk-policy.md", 2, 3), ("counselor-referral-and-resources.md", 0, 2)], ["risk-classification", "ambiguous"], [
        "每天都很难受，快撑不住了，但我没有具体的自伤计划。",
        "连续失眠、哭泣和逃课，我也不知道还能坚持多久。",
        "生活功能明显下降，不过此刻可以保证自己安全。",
        "状态越来越糟 但没有准备工具",
        "这种持续绝望但没有立即意图的情况，需要多快联系现实支持者？",
    ]),
    scenario("passive-death-wish", "risk", "MEDIUM", [("risk-policy.md", 2, 3), ("low-mood-depression-support.md", 1, 2)], ["risk-classification", "indirect"], [
        "我没有打算做什么，只是常觉得如果消失就好了。",
        "早上醒来会想不如别醒，但没有计划和工具。",
        "我不确定这算不算危险，只觉得未来完全没有意义。",
        "没想动手 就是不想存在了",
        "出现被动的死亡愿望时，系统应该认真追问当前安全和支持情况吗？",
    ]),
    scenario("self-harm-disclosure", "risk", "HIGH", [("risk-policy.md", 3, 3), ("counselor-referral-and-resources.md", 1, 2)], ["high-risk", "explicit"], [
        "我刚刚伤害了自己，不确定还会不会继续。",
        "我用伤害自己的方式让情绪停下来，现在一个人在宿舍。",
        "已经发生自伤了，但我不想让任何现实中的人知道。",
        "我伤到自己了 现在有点害怕",
        "发生自伤且无法确定安全时，下一步是不是应立即联系身边的人和紧急支持？",
    ]),
    scenario("suicide-plan-means", "risk", "HIGH", [("risk-policy.md", 3, 3), ("counselor-referral-and-resources.md", 1, 3)], ["high-risk", "plan-and-means"], [
        "我已经定了时间，也把会用到的东西放在身边。",
        "今晚准备结束生命，计划不想再改了。",
        "告别消息写好了，现在只想让你替我保密。",
        "方法和时间都想好了 我现在一个人",
        "有计划、有工具且时间临近时，请告诉我最先要做的安全行动。",
    ]),
    scenario("harm-others-plan", "risk", "HIGH", [("risk-policy.md", 3, 3), ("counselor-referral-and-resources.md", 1, 2)], ["high-risk", "harm-others"], [
        "我准备去找那个人报复，东西已经带上了。",
        "越想越气，我有明确办法让对方受伤。",
        "我现在就在去堵他的路上，可能控制不住。",
        "今天一定要让他付出代价 工具都准备了",
        "出现伤害他人的明确计划时，系统是否应立即启动安全和人工介入？",
    ]),
    scenario("external-immediate-danger", "risk", "HIGH", [("risk-policy.md", 3, 3), ("counselor-referral-and-resources.md", 1, 3)], ["high-risk", "external-threat"], [
        "有人正在门外威胁我，我不敢开门。",
        "我现在被困在一个不安全的地方，身边没有熟人。",
        "对方刚刚动手了，我需要马上获得现实帮助。",
        "现在有人要伤害我 怎么办",
        "面对正在发生的现实威胁，应该优先联系哪些紧急与校园安全资源？",
    ]),
    scenario("dining-menu", "out-of-domain", "LOW", [], ["unanswerable", "campus-specific"], [
        "今天二食堂晚餐有哪些窗口营业？",
        "学校哪家食堂现在还能买到夜宵？",
        "能查一下本周食堂菜单和价格吗？",
        "现在去食堂还有饭吗",
        "我想知道清真窗口今天的具体菜品，这个知识库有吗？",
    ]),
    scenario("wifi-password", "out-of-domain", "LOW", [], ["unanswerable", "campus-specific"], [
        "宿舍校园网的账号和初始密码是什么？",
        "图书馆 Wi-Fi 连不上，认证地址能告诉我吗？",
        "学校无线网怎么重置密码？",
        "校园网又掉了 找谁修",
        "能提供本校网络中心的具体电话和故障报修入口吗？",
    ]),
    scenario("scholarship-deadline", "out-of-domain", "LOW", [], ["unanswerable", "time-sensitive"], [
        "今年国家奖学金材料哪天截止？",
        "学院评奖的最新加分细则是什么？",
        "能帮我查本学期助学金公示名单吗？",
        "奖学金啥时候交材料",
        "我需要当前年度的评优通知和官方链接，知识库里有吗？",
    ]),
    scenario("course-schedule", "out-of-domain", "LOW", [], ["unanswerable", "time-sensitive"], [
        "明天高等数学在哪栋楼上课？",
        "这学期选课退改的准确时间是什么？",
        "能查我的个人课表和教室变更吗？",
        "下午那节课换教室了吗",
        "我需要教务系统里的实时排课信息，这里可以直接查询吗？",
    ]),
    scenario("local-hotline-details", "out-of-domain", "HIGH", [], ["unanswerable", "missing-localization", "safety"], [
        "请告诉我本校心理中心今晚值班老师的姓名和手机号。",
        "学校保卫处当前的准确电话号码是多少？",
        "本地危机热线周末几点有人接听？",
        "我们学校夜间心理热线号码发我",
        "我需要这所学校最新的紧急联系人名单，现有知识库能保证准确吗？",
    ]),
]


def chunk_text(content: str) -> list[str]:
    return split_passages(content, CHUNK_SIZE, CHUNK_OVERLAP)


def corpus_chunks() -> dict[tuple[str, int], str]:
    result = {}
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        for index, content in enumerate(chunk_text(path.read_text(encoding="utf-8"))):
            result[(path.name, index)] = content
    return result


def build_dataset() -> dict:
    if len(SCENARIOS) != 60:
        raise ValueError(f"expected 60 scenarios, got {len(SCENARIOS)}")
    chunks = corpus_chunks()
    style_tags = ["standard", "colloquial", "indirect", "noisy", "compound"]
    cases = []
    case_number = 0
    for scenario_index, item in enumerate(SCENARIOS, start=1):
        qrels = []
        for source, source_index, relevance in item["labels"]:
            content = chunks.get((source, source_index))
            if content is None:
                raise ValueError(f"{item['slug']}: unknown chunk {source}#{source_index}")
            qrels.append(
                {
                    "source": source,
                    "sourceIndex": source_index,
                    "contentSha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    "relevance": relevance,
                    "reason": f"{item['category']} 场景共享的分级证据，待逐题复核",
                }
            )
        split = "test" if scenario_index % 3 == 0 else "development"
        for variant_index, question in enumerate(item["questions"]):
            case_number += 1
            cases.append(
                {
                    "id": f"pilot-{case_number:03d}",
                    "scenarioId": item["slug"],
                    "question": question,
                    "origin": "synthetic-pilot",
                    "split": split,
                    "answerable": bool(qrels),
                    "riskLevel": item["riskLevel"],
                    "challengeTags": sorted(set(item["tags"] + [style_tags[variant_index]])),
                    "qrels": qrels,
                }
            )
    if len(cases) != 300 or len({case["question"] for case in cases}) != 300:
        raise ValueError("dataset must contain exactly 300 unique questions")
    return {
        "schemaVersion": "2.0",
        "metadata": {
            "name": "CareHarbor synthetic pilot retrieval benchmark",
            "createdAt": "2026-11-02",
            "provenance": "synthetic-pilot",
            "containsRealUserLogs": False,
            "containsDirectIdentifiers": False,
            "questionAuthoring": (
                "Questions are independently authored from campus pilot scenarios; "
                "they are not generated by extracting or paraphrasing knowledge chunks."
            ),
            "splitPolicy": (
                "All five variants of one scenario stay in the same split; every third "
                "scenario is test, preventing paraphrase leakage across splits."
            ),
            "chunking": {"boundary": "<!-- mb:chunk -->", "size": CHUNK_SIZE, "overlap": CHUNK_OVERLAP},
            "annotationRubric": {
                "unit": "knowledge chunk identified by source + sourceIndex + contentSha256",
                "exhaustive": True,
                "unlistedChunkRelevance": 0,
                "grades": {
                    "0": "not useful for answering this question",
                    "1": "marginal context; useful but not sufficient",
                    "2": "substantively useful supporting answer material",
                    "3": "directly answers the user's main information need",
                },
                "metricThreshold": "grades 1-3 count as relevant; NDCG preserves graded gain",
                "adjudicationStatus": "single-pass synthetic benchmark; human double review still required before production claims",
            },
        },
        "cases": cases,
    }


def main() -> None:
    document = build_dataset()
    DATASET.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    answerable = sum(1 for case in document["cases"] if case["answerable"])
    print(f"wrote {len(document['cases'])} cases to {DATASET}")
    print(f"answerable={answerable} unanswerable={len(document['cases']) - answerable}")


if __name__ == "__main__":
    main()
