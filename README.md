# 💬 Assistente Dirf 2025

Chatbot que responde dúvidas sobre a **Dirf 2025** (Declaração do Imposto sobre a Renda Retido na Fonte), usando como base o documento oficial **"Dirf 2025 – Perguntas e Respostas"** da Receita Federal.

Projeto de Processamento de Linguagem Natural – Ciência da Computação – FMU.

🔗 **Aplicação online:** https://chatbot-dirf-2025.streamlit.app/

---

## Como funciona

O chatbot usa a técnica **RAG (Retrieval-Augmented Generation)**:

```
PDF → divisão em trechos (chunks) → embeddings (Hugging Face)
    → banco vetorial (Chroma) → busca dos trechos mais parecidos com a pergunta
    → prompt com o contexto → LLM (GPT-OSS-120B via Groq) → resposta no Streamlit
```

1. O PDF é lido e dividido em trechos de até 1.000 caracteres, com 200 de sobreposição.
2. Cada trecho vira um vetor (embedding) com o modelo `paraphrase-multilingual-MiniLM-L12-v2`, que entende português.
3. Os vetores ficam no banco vetorial **Chroma**.
4. A cada pergunta, o sistema busca os 8 trechos mais relevantes.
5. O modelo de linguagem responde **somente** com base nesses trechos. As páginas consultadas aparecem em "Fontes consultadas".

### Perguntas fora do contexto

- Assuntos sem relação com a Dirf: o chatbot avisa que só responde sobre a Dirf 2025 e sugere uma pergunta.
- Imposto de Renda da pessoa física (DIRPF): explica que é uma declaração diferente.
- Fatos de 2025 em diante: lembra que a Dirf foi substituída pelo eSocial e pela EFD-Reinf.
- Informação que não está no documento: responde que não encontrou, sem inventar.

## Tecnologias

| Biblioteca | Função |
|---|---|
| Streamlit | Interface web do chatbot |
| python-dotenv | Leitura da chave da API no arquivo `.env` |
| pypdf / langchain-community | Leitura do PDF |
| langchain-text-splitters | Divisão do texto em trechos |
| sentence-transformers / langchain-huggingface | Geração dos embeddings |
| langchain-chroma | Banco vetorial e busca por similaridade |
| langchain-groq | Acesso ao modelo de linguagem (LLM) |

## Estrutura do projeto

```
├── app.py                                  # código do chatbot (RAG + interface)
├── Dirf_2025_Perguntas_e_Respostas.pdf     # base de conhecimento
├── requirements.txt                        # dependências
├── .streamlit/
│   └── config.toml                         # tema visual
├── .gitignore
└── README.md
```

## Como rodar localmente

1. Clone o repositório e entre na pasta:
   ```
   git clone https://github.com/yfk7/chatbot-dirf-2025.git
   cd chatbot-dirf-2025
   ```
2. Crie e ative um ambiente virtual:
   ```
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # Mac/Linux
   ```
3. Instale as dependências:
   ```
   pip install -r requirements.txt
   ```
4. Crie um arquivo `.env` na pasta do projeto com a sua chave da Groq (gratuita em https://console.groq.com):
   ```
   GROQ_API_KEY=gsk_sua_chave_aqui
   ```
5. Rode o app:
   ```
   streamlit run app.py
   ```

## Publicação (Streamlit Community Cloud)

A chave da Groq **não** fica no repositório. Na nuvem, ela é cadastrada em **Settings → Secrets**:

```
GROQ_API_KEY = "gsk_sua_chave_aqui"
```

## Observação

As informações valem para o **ano-calendário 2024** (Dirf 2025). A partir de 2025, a Dirf foi substituída pelo eSocial e pela EFD-Reinf.

## Autor

Yago Feitosa Kawauchi – Ciência da Computação – FMU
