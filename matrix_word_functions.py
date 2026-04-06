import time as t
import asyncio 
import lmstudio as lms
import re

def remove_between(text, start_marker, end_marker):
    if not all(isinstance(arg, str) for arg in [text, start_marker, end_marker]):
        raise ValueError("All arguments must be strings.")

    # Escape markers to avoid regex special character issues
    pattern = re.escape(start_marker) + r".*?" + re.escape(end_marker)
    return re.sub(pattern, "", text, flags=re.DOTALL)

async def get_matrix_word():

    initial_prompt = "Por favor, no papel de um professor buscando alfabetizar um adulto usando o Método Paulo Freire, faça perguntas - uma de cada vez, sempre esperando a resposta do aluno antes de fazer a próxima - sobre a vida de seu aluno - o usuário - de forma conversacional e natural. Use linguagem simples que uma pessoa sem educação possa entender"
    final_prompt = "Por favor, ainda no papel de um professor buscando alfabetizar um adulto usando o Método Paulo Freire, use as informações que você acabou de receber sobre o aluno - o usuário - para escolher uma palavra que seja significativa para ele. Preferivelmente uma que ele tenha usado várias vezes, que seja de fácil pronúncia e tenha três ou mais sílabas. Responda com apenas essa palavra, sem quaisqueres tipos de marcação ou afins"
    CHAT.add_user_message(initial_prompt)
    
    start = t.time()
    while t.time() - start < DURATION:                
        prediction_stream = await MODEL.respond_stream(
            CHAT,
            on_message=CHAT.append,
        )

        print("Minerva:")

        async for fragment in prediction_stream:
            print(fragment.content, end="", flush=True)
        print()

        try:
            user_input = await asyncio.to_thread(input, "Sua resposta (deixe-a em branco para encerrar o programa): ")
        except EOFError:
            print()
            break
        if not user_input:
            break
        CHAT.add_user_message(user_input)
        
    CHAT.add_user_message(final_prompt)
        
    matrix_word = await MODEL.respond(
        CHAT,
        on_message=CHAT.append,
    )     

    matrix_word = remove_between(matrix_word.content, '<think>', '</think>')

    return matrix_word    

async def matrix_word_talk(matrix_word):
    initial_prompt = f'Por favor, ainda no papel de um professor buscando alfabetizar um adulto usando o Método Paulo Freire e tendo em mente a palavra geradora {matrix_word}, faça ao seu aluno - o usuário - perguntas sobre o que essa palavra significa para ele e como ela está presente em sua realidade. Faça uma pergunta de cada vez e aguarde a resposta do usuário antes de fazer a próxima. Use linguagem natural, conversacional e simples, de forma que uma pessoa sem educação possa lhe entender'
    CHAT.add_user_message(initial_prompt)
    start = t.time()

    while t.time() - start < DURATION:                
        prediction_stream = await MODEL.respond_stream(
            CHAT,
            on_message=CHAT.append,
        )

        print("Minerva:")

        async for fragment in prediction_stream:
            print(fragment.content, end="", flush=True)
        print()

        try:
            user_input = await asyncio.to_thread(input, "Sua resposta (deixe-a em branco para encerrar o programa): ")
        except EOFError:
            print()
            break
        if not user_input:
            break
        CHAT.add_user_message(user_input)
        

async def main():
    global MODEL
    global CHAT 
    global DURATION
    
    async with lms.AsyncClient() as client:
        MODEL = await client.llm.model("deepseek/deepseek-r1-0528-qwen3-8b")
        CHAT = lms.Chat()
        DURATION = 60 # segundos

        matrix_word = await get_matrix_word()
        print(f"A palavra geradora é: {matrix_word}")

        await matrix_word_talk(matrix_word)

asyncio.run(main())

# A próxima coisa importante a ser feita é o sistema que aceita desenhos do usuário da palavra geradora e os rabiscos de sua grafia