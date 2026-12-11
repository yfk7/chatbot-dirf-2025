import os
import random

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = "Dirf_2025_Perguntas_e_Respostas.pdf"
NOME_DOCUMENTO = "a Dirf 2025 (Declaração do Imposto sobre a Renda Retido na Fonte), com base no documento Perguntas e Respostas da Receita Federal"
TITULO_APP = "Assistente Dirf 2025"

MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODELO_LLM = "openai/gpt-oss-120b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
K_TRECHOS = 8


load_dotenv()


def obter_chave_groq():
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


GROQ_API_KEY = obter_chave_groq()


st.set_page_config(page_title=TITULO_APP, page_icon="💬", layout="centered")

COR = "#2563EB"


def limpar_html(html):
    return "\n".join(linha.strip() for linha in html.splitlines() if linha.strip())

st.markdown(limpar_html(f"""
<style>
    #MainMenu, footer, [data-testid="stDecoration"] {{ display: none; }}
    header[data-testid="stHeader"] {{ background: transparent; }}

    .block-container {{ padding-top: 2.5rem; max-width: 760px; }}

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stBottom"],
    [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{
        background: #FFFFFF !important;
    }}
    .stApp, .stApp p, .stApp li, .stApp span, .stApp label,
    .stApp summary, .stApp strong, .stApp code {{ color: #1E293B; }}
    [data-testid="stSidebar"] {{ background: #F4F7FE !important; }}
    [data-testid="stSidebar"] * {{ color: #1E293B; }}
    [data-testid="stExpander"] details {{
        background: #FFFFFF; border: 1px solid #E2E8F0 !important; border-radius: 12px;
    }}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: #64748B !important; }}
    [data-testid="stChatInput"] {{ background: transparent !important; border: none !important; }}
    [data-testid="stChatInput"] > div {{
        background: #FFFFFF !important;
        border: 2px solid {COR} !important;
        border-radius: 16px !important;
        box-shadow: 0 2px 10px rgba(37, 99, 235, 0.10);
    }}
    [data-testid="stChatInput"] textarea {{ color: #1E293B !important; background: transparent !important; }}
    [data-testid="stChatInput"] textarea::placeholder {{ color: #94A3B8 !important; }}

    .topo {{
        text-align: center; margin-bottom: 1.8rem; padding: 2rem 1.5rem 1.6rem;
        border-radius: 24px; border: 1px solid #E5ECFB;
        background:
            radial-gradient(circle at 15% 0%, rgba(37, 99, 235, .10), transparent 45%),
            radial-gradient(circle at 85% 100%, rgba(14, 165, 233, .10), transparent 45%),
            #FFFFFF;
    }}
    .topo .icone {{
        width: 56px; height: 56px; margin: 0 auto .9rem; border-radius: 16px;
        display: flex; align-items: center; justify-content: center; font-size: 1.7rem;
        background: linear-gradient(135deg, {COR}, #0EA5E9);
        box-shadow: 0 8px 20px rgba(37, 99, 235, .30);
    }}
    .topo .selo, .topo .selo * {{ color: {COR} !important; }}
    .topo .selo {{
        display: inline-block; background: #EEF3FF; border: 1px solid #DBE5FE;
        font-size: .72rem; font-weight: 700; letter-spacing: .06em;
        padding: .25rem .8rem; border-radius: 999px; margin-bottom: .8rem;
    }}
    .topo h1 {{
        font-size: 2.4rem; font-weight: 800; margin: 0; padding: 0;
        letter-spacing: -.02em; line-height: 1.15;
    }}
    .topo h1, .topo h1 span {{ color: #0F172A !important; }}
    .topo h1 .destaque {{
        background: linear-gradient(90deg, {COR}, #0EA5E9);
        -webkit-background-clip: text; background-clip: text;
        -webkit-text-fill-color: transparent; color: transparent !important;
    }}
    .topo h1 a, .topo [data-testid="stHeaderActionElements"] {{ display: none !important; }}
    .topo p {{ color: #64748B !important; font-size: 1rem; margin: .6rem auto 0; max-width: 620px; }}

    [data-testid="stChatMessage"] {{
        border-radius: 16px; padding: .9rem 1rem; margin-bottom: .6rem;
        background: #F8FAFC; border: 1px solid #EEF2F7;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        background: #EEF3FF; border-color: #DBE5FE;
    }}

    .stButton > button {{
        border-radius: 12px; border: 1px solid #DBE5FE; background: #fff;
        color: #1E293B; text-align: left; padding: .6rem .9rem;
        transition: all .15s ease;
    }}
    .stButton > button:hover, .stButton > button:hover * {{
        border-color: {COR}; color: {COR} !important; background: #F4F7FE;
    }}

    [data-testid="stChatInput"] > div:focus-within {{
        box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.15);
    }}

    [data-testid="stSidebar"] {{ border-right: 1px solid #EEF2F7; }}
    .aviso {{
        background: #fff; border-left: 4px solid {COR}; border-radius: 8px;
        padding: .75rem .9rem; font-size: .9rem; color: #334155;
    }}
</style>
"""), unsafe_allow_html=True)

st.markdown(limpar_html(f"""
<div class="topo">
    <div class="icone">💬</div>
    <div class="selo">RECEITA FEDERAL · ANO-CALENDÁRIO 2024</div>
    <h1>Assistente <span class="destaque">Dirf 2025</span></h1>
    <p>Tire suas dúvidas sobre a Declaração do Imposto sobre a Renda Retido na Fonte.</p>
</div>
"""), unsafe_allow_html=True)

if not GROQ_API_KEY:
    st.error("Chave GROQ_API_KEY não encontrada. No computador, crie o arquivo .env com GROQ_API_KEY=sua_chave. "
             "No Streamlit Cloud, cadastre a chave em Settings → Secrets.")
    st.stop()

if not os.path.exists(PDF_PATH):
    st.error(f"Arquivo '{PDF_PATH}' não encontrado na pasta do projeto. Verifique o nome em PDF_PATH.")
    st.stop()


def carregar_pdf(caminho):
    loader = PyPDFLoader(caminho)
    return loader.load()


def dividir_em_chunks(documentos):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documentos)


def criar_embeddings():
    return HuggingFaceEmbeddings(model_name=MODELO_EMBEDDINGS)


def criar_banco_vetorial(chunks, embeddings):
    return Chroma.from_documents(documents=chunks, embedding=embeddings)


def criar_retriever(banco):
    return banco.as_retriever(search_kwargs={"k": K_TRECHOS})


def criar_llm():
    return ChatGroq(model=MODELO_LLM, temperature=0, api_key=GROQ_API_KEY)


PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Você é um assistente que responde dúvidas sobre {nome_documento}. "
        "Responda em português, de forma clara e objetiva, usando SOMENTE as informações do contexto abaixo. "
        "Se a resposta não estiver no contexto, diga que não encontrou essa informação no documento "
        "e não invente nada.\n"
        "Regras para perguntas fora do contexto:\n"
        "- Se a pergunta não tiver relação com a Dirf (ex.: futebol, receitas, outros assuntos), "
        "diga com educação que você só responde dúvidas sobre a Dirf 2025 e sugira um exemplo de pergunta.\n"
        "- Se a pergunta for sobre a declaração do Imposto de Renda da pessoa física (DIRPF), "
        "explique que ela é diferente da Dirf e que você não trata desse assunto.\n"
        "- Se a pergunta for sobre fatos de 2025 em diante, lembre que a Dirf foi substituída "
        "pelo eSocial e pela EFD-Reinf.\n"
        "- Se for só um cumprimento (ex.: oi, obrigado), responda de forma simpática e curta.\n\n"
        "Contexto:\n{contexto}",
    ),
    ("human", "{pergunta}"),
])


def formatar_contexto(trechos):
    partes = []
    for i, doc in enumerate(trechos, start=1):
        pagina = doc.metadata.get("page", 0) + 1
        partes.append(f"[Trecho {i} - página {pagina}]\n{doc.page_content}")
    return "\n\n".join(partes)


def responder(pergunta, retriever, llm):
    trechos = retriever.invoke(pergunta)
    contexto = formatar_contexto(trechos)
    cadeia = PROMPT | llm
    resposta = cadeia.invoke({
        "nome_documento": NOME_DOCUMENTO,
        "contexto": contexto,
        "pergunta": pergunta,
    })
    return resposta.content, trechos


@st.cache_resource(show_spinner="Processando o documento, aguarde...")
def inicializar_chatbot(caminho_pdf):
    documentos = carregar_pdf(caminho_pdf)
    documentos = [d for d in documentos if d.page_content.strip()]
    if not documentos:
        raise ValueError(
            f"nenhum texto foi encontrado em '{caminho_pdf}'. O PDF parece ser escaneado "
            "(páginas só com imagem). Use a versão do PDF que passou por OCR."
        )
    chunks = dividir_em_chunks(documentos)
    embeddings = criar_embeddings()
    banco = criar_banco_vetorial(chunks, embeddings)
    retriever = criar_retriever(banco)
    llm = criar_llm()
    return retriever, llm, len(documentos), len(chunks)


try:
    retriever, llm, n_paginas, n_chunks = inicializar_chatbot(PDF_PATH)
except Exception as erro:
    st.error(f"Erro ao preparar o chatbot: {erro}")
    st.stop()

with st.sidebar:
    st.markdown("### 💬 Assistente Dirf 2025")
    st.markdown(
        '<div class="aviso">As respostas vêm do documento <b>Perguntas e Respostas da Dirf 2025</b>, '
        'da Receita Federal, e valem para o <b>ano-calendário 2024</b>. '
        'A partir de 2025, a Dirf foi substituída pelo eSocial e pela EFD-Reinf.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    if st.button("➕  Nova conversa", use_container_width=True):
        st.session_state.mensagens = []
        st.rerun()

    st.write("")
    with st.expander("Detalhes técnicos"):
        st.caption(f"Arquivo: {PDF_PATH}")
        st.caption(f"Páginas com texto: {n_paginas}")
        st.caption(f"Chunks: {n_chunks}")
        st.caption(f"Trechos por pergunta: {K_TRECHOS}")
        st.caption(f"Modelo: {MODELO_LLM}")


if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

if st.session_state.mensagens and st.session_state.mensagens[-1]["role"] == "user":
    st.session_state.mensagens.pop()

PERGUNTAS_EXEMPLO = [
    "Qual é o prazo de entrega da Dirf 2025?",
    "Quem é obrigado a entregar a Dirf?",
    "Qual é a multa por atraso na entrega?",
    "Como faço para retificar a Dirf?",
]

PERGUNTAS_SUGESTAO = PERGUNTAS_EXEMPLO + [
    "Preciso de certificado digital para entregar a Dirf?",
    "Quais rendimentos devem ser informados na Dirf?",
    "O que é o NIF e quando ele é obrigatório?",
    "Como informar o plano de saúde coletivo empresarial?",
    "O que são rendimentos recebidos acumuladamente?",
    "Até quando devo entregar o comprovante de rendimentos?",
    "A Dirf ainda existe em 2025?",
    "Qual é a multa por não entregar o comprovante de rendimentos?",
]


def escolher_exemplo(texto):
    st.session_state.pergunta_pendente = texto


pergunta_pendente = st.session_state.pop("pergunta_pendente", None)

if not st.session_state.mensagens and not pergunta_pendente:
    with st.chat_message("assistant"):
        st.markdown(
            "Olá! 👋 Eu respondo dúvidas sobre a **Dirf 2025** com base no material oficial "
            "da Receita Federal. Escreva sua pergunta abaixo ou escolha um exemplo:"
        )
    col1, col2 = st.columns(2)
    for i, exemplo in enumerate(PERGUNTAS_EXEMPLO):
        with (col1 if i % 2 == 0 else col2):
            st.button(exemplo, key=f"exemplo_{i}", use_container_width=True,
                      on_click=escolher_exemplo, args=(exemplo,))

for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


pergunta = st.chat_input("Pergunte algo sobre a Dirf...") or pergunta_pendente

if pergunta:
    st.session_state.mensagens.append({"role": "user", "content": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        with st.spinner("Consultando o documento..."):
            try:
                texto, trechos = responder(pergunta, retriever, llm)
            except Exception as erro:
                texto, trechos = f"Não foi possível gerar a resposta agora. Detalhe: {erro}", []

        st.markdown(texto)

        if trechos:
            paginas = sorted({doc.metadata.get("page", 0) + 1 for doc in trechos})
            with st.expander(f"📄 Fontes consultadas (páginas {', '.join(map(str, paginas))})"):
                for i, doc in enumerate(trechos, start=1):
                    st.markdown(f"**Trecho {i} – página {doc.metadata.get('page', 0) + 1}**")
                    st.caption(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))

    st.session_state.mensagens.append({"role": "assistant", "content": texto})


def mostrar_sugestoes():
    feitas = {m["content"] for m in st.session_state.mensagens if m["role"] == "user"}
    opcoes = [p for p in PERGUNTAS_SUGESTAO if p not in feitas]
    if not opcoes:
        return
    sorteio = random.Random(len(st.session_state.mensagens))
    escolhidas = sorteio.sample(opcoes, min(3, len(opcoes)))
    st.caption("Você também pode perguntar:")
    for i, sugestao in enumerate(escolhidas):
        st.button(sugestao, key=f"sugestao_{len(st.session_state.mensagens)}_{i}",
                  use_container_width=True, on_click=escolher_exemplo, args=(sugestao,))


if st.session_state.mensagens and st.session_state.mensagens[-1]["role"] == "assistant":
    mostrar_sugestoes()
