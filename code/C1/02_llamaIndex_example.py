import os
# os.environ['HF_ENDPOINT']='https://hf-mirror.com'
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings 
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 从 .env 文件加载环境变量（例如 API Key）
load_dotenv()

# 配置 LLM：这里通过 OpenAI 兼容接口接入 AIHubmix 平台
# - model: 选择调用的模型名称
# - api_key: 从环境变量读取密钥，避免把密钥硬编码到代码中
# - api_base: 兼容 OpenAI 的服务地址
# - is_chat_model: 指定当前模型是对话式模型
Settings.llm = OpenAILike(
    model="glm-4.7-flash-free",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    api_base="https://aihubmix.com/v1",
    is_chat_model=True
)

# 备用写法：可直接接入 DeepSeek 的 OpenAI 兼容接口
# Settings.llm = OpenAI(
#     model="deepseek-chat",
#     api_key=os.getenv("DEEPSEEK_API_KEY"),
#     api_base="https://api.deepseek.com"
# )
# 配置向量嵌入模型：用于把文本转换为向量，支持语义检索
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

# 读取本地文档（这里读取一个 markdown 文件）并解析为 Document 列表
docs = SimpleDirectoryReader(input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]).load_data()

# 根据文档构建向量索引（VectorStoreIndex）
index = VectorStoreIndex.from_documents(docs)

# 基于索引创建查询引擎
query_engine = index.as_query_engine()

# 打印查询引擎使用的 Prompt 模板，便于理解底层调用链路
print(query_engine.get_prompts())

# 发送自然语言问题，触发“检索 + 生成”流程并输出答案
print(query_engine.query("文中举了哪些例子?"))
