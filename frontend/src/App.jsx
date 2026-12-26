import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";


export default function App() {
  const [docs, setDocs] = useState([]);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const endRef = useRef(null);

  const fetchDocs = async () => {
    try {
      const res = await fetch(`${API_BASE}/documents`);
      if (res.ok) {
        const data = await res.json();
        setDocs(data.documents || []);
      }
    } catch {
      // Backend may not be started yet
    }
  };

  useEffect(() => {
    fetchDocs();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadStatus(`Uploading ${file.name}...`);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/upload-pdf`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        setUploadStatus(`Upload failed: ${data.detail || "Unknown error"}`);
      } else {
        setUploadStatus(`Indexed ${data.filename} (${data.chunks_indexed} chunks)`);
        await fetchDocs();
      }
    } catch (err) {
      setUploadStatus(`Upload error: ${err.message}`);
    } finally {
      e.target.value = "";
    }
  };

  const updateLastAssistant = (updater) => {
    setMessages((prev) => {
      const next = [...prev];
      const last = { ...next[next.length - 1] };
      next[next.length - 1] = updater(last);
      return next;
    });
  };

  const handleSend = async (e) => {
    e.preventDefault();
    const question = input.trim();
    if (!question || isStreaming) return;

    const historyForApi = [
      ...messages.map(({ role, text }) => ({ role, text })),
      { role: "user", text: question },
    ];

    setInput("");
    setIsStreaming(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", text: question },
      { role: "model", text: "", toolEvents: [], isError: false },
    ]);

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: historyForApi }),
      });

      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }

      // Browser EventSource only supports GET; fetch + ReadableStream parses POST SSE
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const rawEvent of events) {
          const line = rawEvent.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;

          const event = JSON.parse(line.slice(6));
          if (event.type === "token") {
            updateLastAssistant((msg) => ({ ...msg, text: msg.text + event.text }));
          } else if (event.type === "tool_call") {
            updateLastAssistant((msg) => ({
              ...msg,
              toolEvents: [
                ...msg.toolEvents,
                `Calling ${event.name}(${JSON.stringify(event.args)})`,
              ],
            }));
          } else if (event.type === "tool_result") {
            updateLastAssistant((msg) => ({
              ...msg,
              toolEvents: [
                ...msg.toolEvents,
                `${event.name} → ${event.summary}`,
              ],
            }));
          } else if (event.type === "error") {
            updateLastAssistant((msg) => ({
              ...msg,
              text: msg.text || `Error: ${event.message}`,
              isError: true,
            }));
          }
        }
      }
    } catch (err) {
      updateLastAssistant((msg) => ({
        ...msg,
        text: `Connection error: ${err.message}`,
        isError: true,
      }));
    } finally {
      setIsStreaming(false);
    }
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <h2>AI Study Assistant</h2>
        <label className="upload-btn">
          Upload PDF
          <input type="file" accept=".pdf" onChange={handleUpload} hidden />
        </label>
        {uploadStatus && <p className="status">{uploadStatus}</p>}

        <h3>Indexed PDFs</h3>
        {docs.length === 0 ? (
          <p className="muted">No PDFs indexed yet.</p>
        ) : (
          <ul className="doc-list">
            {docs.map((doc) => (
              <li key={doc.filename}>
                <span>{doc.filename}</span>
                <small>{doc.chunks} chunks</small>
              </li>
            ))}
          </ul>
        )}
      </aside>

      <main className="chat">
        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              Ask about your uploaded notes, ask which PDFs are indexed, or ask a general study question.
            </div>
          )}

          {messages.map((msg, i) => (
            <div key={i} className={`bubble ${msg.role} ${msg.isError ? "error" : ""}`}>
              {msg.toolEvents?.length > 0 && (
                <div className="tools">
                  {msg.toolEvents.map((ev, j) => (
                    <div key={j} className="tool-badge">
                      {ev}
                    </div>
                  ))}
                </div>
              )}
              <div className="text">
                {msg.text || (isStreaming && i === messages.length - 1 ? "Thinking..." : "")}
              </div>
            </div>
          ))}
          <div ref={endRef} />
        </div>

        <form className="composer" onSubmit={handleSend}>
          <input
            type="text"
            placeholder="Ask your notes anything..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={isStreaming}
          />
          <button type="submit" disabled={isStreaming || !input.trim()}>
            {isStreaming ? "..." : "Send"}
          </button>
        </form>
      </main>
    </div>
  );
}
