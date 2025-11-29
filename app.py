# app.py
from flask import Flask, render_template, request, jsonify
from embedding_loader import load_and_index
from rag_chain import create_rag_and_summary_chains
import re

app = Flask(__name__)
retrieval_chain, summary_chain, memory, retriever = create_rag_and_summary_chains()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    file_path = f"data/{file.filename}"
    file.save(file_path)
    load_and_index(file_path)
    return jsonify({"message": "✅ File embedded successfully."})

def get_query_answer(response):
    # Assume 'answer' is the raw string
    raw_output = str(response)

    # Extract "Question" and "Answer" portions only
    question_match = re.search(r'Question:\s*(.*?)\n', raw_output, re.DOTALL)
    answer_match = re.search(r'Answer:\s*(.*)\n', raw_output, re.DOTALL)
    print('Here')
    user_question = question_match.group(1).strip() #if question_match else user_query
    answer_text = answer_match.group(1).strip() if answer_match else raw_output.strip()
    return user_question, answer_text

@app.route('/chat', methods=['POST'])
def chat():
    print('Chat route')
    user_input = request.json['message']
    mode = request.json['mode']  # 'qa' or 'summary'
    print(mode)
    if mode == 'summary':
        docs = retriever.invoke(user_input)
        context = "\n\n".join([d.page_content for d in docs])
        response = summary_chain.invoke({
            #"chat_history": memory.load_memory_variables({}),
            "input": context
        })
        #response = summary_chain.invoke({"context": user_input})
        #answer = response["text"]
    else:
        response = retrieval_chain.invoke({
            "input": user_input,
            #"chat_history": memory.load_memory_variables({})
        })
        answer = response.get("answer", "No answer generated.")
        print("Answer:", answer)
        user_input, answer = get_query_answer(answer)
        #user_input, answer = get_query_answer(answer)
        '''response = rag_chain.invoke({
            "input": user_input,
            "chat_history": memory.load_memory_variables({})["chat_history"]
        })
        answer = response["answer"]'''
        #memory.save_context({"input": user_input}, {"output": answer})
        #print("Answer:", response)
        
        '''memory.chat_memory.add_user_message(user_input)
        memory.chat_memory.add_ai_message(answer)'''

    return jsonify({"response": answer})

if __name__ == '__main__':
    app.run(debug=True)
