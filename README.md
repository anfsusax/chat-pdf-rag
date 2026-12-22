# Chat com conteúdo de PDFs

Aplicação de perguntas e respostas com RAG (Retrieval-Augmented Generation). O projeto extrai texto de PDFs e arquivos TXT, divide o conteúdo em trechos, cria embeddings, recupera os trechos mais próximos da pergunta e usa um modelo de linguagem para responder com referências às fontes.

## Funcionalidades

- Upload de vários arquivos PDF e TXT pela interface.
- Leitura adicional dos arquivos PDF e TXT colocados em `inputs/`.
- Busca por similaridade do cosseno sobre embeddings.
- Respostas em português, limitadas ao contexto recuperado, com nome do arquivo e página quando disponível.
- Tratamento explícito de perguntas sem resposta encontrada no material.
- Limite de 20 MB por arquivo.

## Executar localmente

Requer Python 3.10 ou superior e uma chave da API OpenAI.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:OPENAI_API_KEY = "sua-chave"
streamlit run app.py
```

Também é possível informar a chave diretamente na barra lateral do aplicativo. Ela não é persistida pelo projeto. A chave e o conteúdo dos documentos são enviados à API OpenAI para criar embeddings e gerar respostas; não use documentos que não possam ser compartilhados com esse serviço.

Coloque PDFs ou arquivos TXT em `inputs/`, ou carregue-os pela interface. O arquivo `inputs/exemplo.txt` contém sentenças para experimentar o projeto. Para testar com PDFs, adicione documentos próprios à pasta ou use o botão de upload.

## Como usar

1. Abra o aplicativo e informe a chave da API.
2. Adicione documentos via upload ou na pasta `inputs/`.
3. Clique em **Indexar documentos**.
4. Faça perguntas no campo do chat e confira as fontes citadas.

Sempre reindexe após alterar os documentos. A indexação fica na sessão atual e não é salva em banco de dados.

## Decisões e aprendizados

- **Embeddings e similaridade:** cada trecho é transformado em vetor; a similaridade do cosseno seleciona contexto semanticamente próximo da pergunta.
- **Sobreposição de trechos:** os 200 caracteres compartilhados entre trechos ajudam a preservar o contexto nas fronteiras.
- **Rastreabilidade:** metadados de arquivo e página acompanham cada trecho até a resposta.
- **Limite de contexto:** são enviados ao modelo os cinco trechos mais relevantes, em vez do documento inteiro.
- **Limites do método:** PDFs escaneados sem camada de texto necessitam de OCR, que não faz parte deste protótipo. A qualidade das respostas depende da extração, da divisão e da relevância dos trechos recuperados.
- **Privacidade:** embeddings e perguntas são processados pela API configurada. O projeto não armazena a chave nem envia conteúdo para outro destino.

## Testes

```powershell
python -m unittest discover -s tests -v
```

Os testes cobrem extração de TXT, divisão com sobreposição e ordenação dos resultados por similaridade.

## Possíveis evoluções

- Usar OCR para PDFs digitalizados.
- Persistir os vetores em um banco vetorial e permitir coleções por usuário.
- Adicionar filtros por documento, avaliação de respostas e testes com perguntas de referência.
- Exibir trechos recuperados para facilitar a conferência das citações.

## Capturas de tela

Adicione aqui capturas da tela de indexação e de uma conversa com fontes citadas após executar a aplicação.
