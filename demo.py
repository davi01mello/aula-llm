from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.7,
)

def rodar(titulo, mensagens):
    print(f"\n{'='*60}")
    print(f"  {titulo}")
    print(f"{'='*60}")
    resposta = llm.invoke(mensagens)
    print(resposta.content)

#Diferença de um prompt vago e um estruturado!

rodar(
    "PROMPT vago",
    [HumanMessage(content="me fala sobre inteligência artificial")]
)

rodar(
    "PROMPT estruturado",
    [
        SystemMessage(content="Você é um professor de tecnologia explicando para alunos de graduação sem experiência em IA."),
        HumanMessage(content=(
            "Explique o que é inteligência artificial em exatamente 3 bullet points. "
            "Cada bullet deve ter no máximo 1 frase. Use linguagem simples, sem jargão."
        ))
    ]
)


#  teste 2: Sem raciocínio vs. Chain of Thought


pergunta = "Um trem sai de Recife às 8h a 90km/h. Outro sai de João Pessoa às 9h a 60km/h em direção a Recife. A distância entre as cidades é 120km. Eles se encontram?"

rodar(
    "SEM RACIOCINIO EXPLICITO",
    [HumanMessage(content=pergunta)]
)

rodar(
    "COM RACIOCINIO EXPLICITO",
    [HumanMessage(content=f"{pergunta}\n\nPense passo a passo antes de responder, e traga em passos como fazer.")]
)


# teste 3: Sem persona vs. Com persona


rodar(
    "SEM PERSONA",
    [HumanMessage(content="o que é um contrato de prestação de serviço?")]
)

rodar(
    " COM PERSONA E RESTRIÇÕES",
    [
        SystemMessage(content=(
            "Você é um advogado especialista em direito empresarial brasileiro. "
            "Responda de forma direta e prática, como se estivesse orientando um cliente pequeno empresário. "
            "Máximo de 4 frases."
        )),
        HumanMessage(content="o que é um contrato de prestação de serviço e por que eu preciso de um?")
    ]
)

print(f"\n{'='*60}")
print("  Fim das demos!")
print(f"{'='*60}\n")