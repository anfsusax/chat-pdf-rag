import os
from pathlib import Path

import streamlit as st
from openai import OpenAI

from rag import answer_question, build_index, load_documents


INPUTS_DIR = Path(__file__).parent / "inputs"

st.set_page_config(page_title="Chat com seus documentos", page_icon="📚")
st.title("📚 Chat com seus documentos")
st.caption("Faça perguntas e receba respostas fundamentadas nos seus PDFs e arquivos de texto.")

with st.sidebar:
    st.header("Configuração")
    api_key = st.text_input(
        "Chave da API OpenAI",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="A chave é usada somente nesta sessão e não é salva pelo aplicativo.",
    )
    embedding_model = st.text_input("Modelo de embeddings", value="text-embedding-3-small")
    chat_model = st.text_input("Modelo de resposta", value="gpt-4o-mini")
    uploaded_files = st.file_uploader(
        "Adicione PDFs ou arquivos TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    index_button = st.button("Indexar documentos", type="primary", use_container_width=True)
    st.caption("Também são carregados arquivos PDF e TXT colocados na pasta `inputs/`.")

if "index" not in st.session_state:
    st.session_state.index = None
if "messages" not in st.session_state:
    st.session_state.messages = []

uploaded_content = [
    (file.name, file.getvalue())
    for file in (uploaded_files or [])
]
local_content = []
if INPUTS_DIR.exists():
    local_content = [
        (path.name, path.read_bytes())
        for path in sorted(INPUTS_DIR.iterdir())
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
    ]
all_documents = local_content + uploaded_content

if index_button:
    if not api_key:
        st.error("Informe sua chave da API OpenAI na barra lateral.")
    elif not all_documents:
        st.error("Adicione um PDF ou TXT ou coloque um arquivo na pasta `inputs/`.")
    else:
        try:
            with st.spinner("Lendo documentos e criando os embeddings..."):
                client = OpenAI(api_key=api_key)
                chunks, vectors = build_index(
                    client,
                    load_documents(all_documents),
                    embedding_model=embedding_model,
                )
                st.session_state.index = (chunks, vectors, embedding_model)
                st.session_state.messages = []
            st.success(f"Indexação concluída: {len(chunks)} trechos prontos para consulta.")
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Falha ao indexar os documentos: {error}")

if st.session_state.index:
    chunks, vectors, indexed_embedding_model = st.session_state.index
    st.info(f"{len(chunks)} trechos indexados. Faça sua pergunta abaixo.")
    if indexed_embedding_model != embedding_model:
        st.warning("O modelo de embeddings foi alterado. Reindexe os documentos antes de perguntar.")
        chat_ready = False
    else:
        chat_ready = True

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("O que você quer saber sobre os documentos?")
    if question and chat_ready:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Buscando nos documentos..."):
                    response = answer_question(
                        OpenAI(api_key=api_key),
                        question,
                        chunks,
                        vectors,
                        embedding_model=embedding_model,
                        chat_model=chat_model,
                    )
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as error:
                st.error(f"Não foi possível responder à pergunta: {error}")
else:
    st.markdown(
        "1. Informe sua chave OpenAI na barra lateral.\n"
        "2. Envie documentos ou adicione arquivos à pasta `inputs/`.\n"
        "3. Clique em **Indexar documentos** e comece a conversar."
    )
