const chatLog = document.getElementById("chat-log");
const sourcesContainer = document.getElementById("sources");
const sourceCount = document.getElementById("source-count");
const modePill = document.getElementById("mode-pill");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question");
const messageTemplate = document.getElementById("message-template");
const sourceTemplate = document.getElementById("source-template");

const welcomeText = "Спроси меня о Scrum, Kanban, DevOps или проектной документации. Я отвечу только по найденным материалам.";

appendMessage("assistant", welcomeText);

function appendMessage(role, text, meta = "") {
  const node = messageTemplate.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  node.querySelector(".message-meta").textContent = meta || (role === "assistant" ? "AI-ассистент" : "Студент");
  node.querySelector(".message-body").textContent = text;
  chatLog.appendChild(node);
  chatLog.scrollTop = chatLog.scrollHeight;
  return node;
}

function renderSources(sources) {
  sourcesContainer.innerHTML = "";
  sourceCount.textContent = String(sources.length);

  if (!sources.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = "После первого ответа здесь появятся релевантные фрагменты базы знаний.";
    sourcesContainer.appendChild(empty);
    return;
  }

  sources.forEach((source) => {
    const node = sourceTemplate.content.firstElementChild.cloneNode(true);
    node.querySelector("strong").textContent = source.title;
    node.querySelector("span").innerHTML = `<span class="source-score">${Number(source.score).toFixed(2)}</span> ${source.source}`;
    node.querySelector("p").textContent = source.excerpt;
    sourcesContainer.appendChild(node);
  });
}

async function sendQuestion(question) {
  const trimmed = question.trim();
  if (!trimmed) {
    return;
  }

  appendMessage("user", trimmed, "Вопрос");
  questionInput.value = "";

  const loadingNode = appendMessage("assistant", "Ищу релевантные документы…", "Обработка");
  loadingNode.classList.add("loading");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ question: trimmed })
    });

    if (!response.ok) {
      throw new Error(`Request failed with status ${response.status}`);
    }

    const data = await response.json();
    loadingNode.remove();
    appendMessage("assistant", data.answer, data.mode || "local-rag");
    modePill.textContent = data.mode || "local-rag";
    renderSources(data.sources || []);
  } catch (error) {
    loadingNode.remove();
    appendMessage("assistant", "Не удалось получить ответ. Проверьте, запущен ли backend и доступен ли `/api/chat`.", "Ошибка");
    renderSources([]);
    modePill.textContent = "offline";
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendQuestion(questionInput.value);
});

document.querySelectorAll(".example").forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.question || button.textContent || "";
    questionInput.focus();
  });
});

renderSources([]);
