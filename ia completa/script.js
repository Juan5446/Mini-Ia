// Red neuronal simple con TensorFlow.js para reconocer saludos
let model;
let emotionModel;
let chatBox, chatForm, userInput;
let conversationHistory = [];
let modelReady = false;
let emotionModelReady = false;

const responses = [
    '¡Hola! ¿En qué puedo ayudarte?',
    '¡Hasta luego! Que tengas un buen día.',
    'Estoy bien, gracias por preguntar.'
];

// --- Utilidades y respuestas alternativas ---
const altGreetings = [
    '¡Hola! ¿En qué puedo ayudarte?',
    '¡Hola! ¿Cómo estás hoy?',
    '¡Saludos! ¿Qué necesitas?',
    '¡Hey! ¿Listo para conversar?'
];
const altGoodbyes = [
    '¡Hasta luego! Que tengas un gran día.',
    '¡Adiós! Vuelve cuando quieras.',
    '¡Nos vemos! Cuídate.',
    '¡Bye! Fue un gusto ayudarte.'
];
const altThanks = [
    '¡De nada! 😊',
    '¡Para eso estoy!',
    '¡Un placer ayudarte!',
    '¡Siempre a tu servicio!'
];
function randomFrom(arr) {
    return arr[Math.floor(Math.random() * arr.length)];
}
function showNotification(msg) {
    if (!document.getElementById('notif-toast')) {
        const toast = document.createElement('div');
        toast.id = 'notif-toast';
        toast.style.position = 'fixed';
        toast.style.bottom = '30px';
        toast.style.left = '50%';
        toast.style.transform = 'translateX(-50%)';
        toast.style.background = '#00fff7';
        toast.style.color = '#222';
        toast.style.padding = '10px 24px';
        toast.style.borderRadius = '18px';
        toast.style.boxShadow = '0 2px 12px #00fff7aa';
        toast.style.fontWeight = 'bold';
        toast.style.zIndex = 9999;
        document.body.appendChild(toast);
    }
    const toast = document.getElementById('notif-toast');
    toast.textContent = msg;
    toast.style.display = 'block';
    setTimeout(() => { toast.style.display = 'none'; }, 1800);
}
function getTimeGreeting() {
    const h = new Date().getHours();
    if (h < 6) return '¡Hola, trasnochador! ¿Qué te trae por aquí tan tarde?';
    if (h < 12) return '¡Buenos días! ¿En qué puedo ayudarte?';
    if (h < 19) return '¡Buenas tardes! ¿Qué necesitas?';
    return '¡Buenas noches! ¿Cómo puedo ayudarte?';
}
function contextualResponse(userMsg) {
    const intent = detectIntent(userMsg);
    if (intent) return handleIntent(intent, userMsg);
    const last = conversationHistory.filter(m => m.sender === 'user').slice(-1)[0];
    const sentiment = simpleSentiment(userMsg);
    if (sentiment === "positivo") return "¡Me alegra mucho escuchar eso! 😃";
    if (sentiment === "negativo") return "Lamento que te sientas así. Si quieres hablar, aquí estoy. 😢";
    if (last && last.text.toLowerCase().includes("gracias")) return randomFrom(altThanks);
    if (userMsg.toLowerCase().includes("quién eres")) return "¡Soy la IA Testela, tu asistente inteligente! 🤖";
    return null;
}
function playReceiveSound() {
    try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const o = ctx.createOscillator();
        const g = ctx.createGain();
        o.type = 'triangle';
        o.frequency.value = 660;
        g.gain.value = 0.08;
        o.connect(g).connect(ctx.destination);
        o.start();
        setTimeout(() => { o.stop(); ctx.close(); }, 120);
    } catch (e) {}
}

// --- Características y entrenamiento de redes neuronales ---
function extractFeatures(text) {
    const lower = text.toLowerCase();
    return [
        text.length / 20,
        text.split(/\s+/).length / 5,
        /hola|buenos dias|saludos|hey|qué tal/.test(lower) ? 1 : 0,
        /adios|hasta luego|bye|nos vemos/.test(lower) ? 1 : 0,
        /como estas|que tal|cómo estás/.test(lower) ? 1 : 0
    ];
}
const trainingData = [
    { input: 'hola', output: [1, 0, 0] },
    { input: 'adios', output: [0, 1, 0] },
    { input: 'como estas', output: [0, 0, 1] },
    { input: 'buenos dias', output: [1, 0, 0] },
    { input: 'hasta luego', output: [0, 1, 0] },
    { input: 'que tal', output: [0, 0, 1] },
    { input: 'buenas tardes', output: [1, 0, 0] },
    { input: 'nos vemos', output: [0, 1, 0] },
    { input: 'hey', output: [1, 0, 0] },
    { input: 'cómo estás', output: [0, 0, 1] }
];
async function trainModel() {
    const xs = tf.tensor2d(trainingData.map(d => extractFeatures(d.input)));
    const ys = tf.tensor2d(trainingData.map(d => d.output));
    model = tf.sequential();
    model.add(tf.layers.dense({ units: 12, inputShape: [5], activation: 'relu' }));
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));
    model.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    await model.fit(xs, ys, { epochs: 300 });
}
async function predictResponse(text) {
    if (!model) return 'Red neuronal no entrenada.';
    const input = tf.tensor2d([extractFeatures(text)]);
    const prediction = model.predict(input);
    const idx = (await prediction.argMax(1).data())[0];
    return responses[idx];
}

// --- Red de emociones ---
function extractEmotionFeatures(text) {
    const lower = text.toLowerCase();
    return [
        text.length / 20,
        text.split(/\s+/).length / 5,
        /feliz|contento|alegre|genial/.test(lower) ? 1 : 0,
        /triste|deprimido|mal|tristeza/.test(lower) ? 1 : 0,
        /enojado|molesto|furioso/.test(lower) ? 1 : 0
    ];
}
const emotionTrainingData = [
    { input: 'estoy feliz', output: [1, 0, 0] },
    { input: 'me siento triste', output: [0, 1, 0] },
    { input: 'estoy enojado', output: [0, 0, 1] },
    { input: 'contento', output: [1, 0, 0] },
    { input: 'deprimido', output: [0, 1, 0] },
    { input: 'molesto', output: [0, 0, 1] },
    { input: 'alegre', output: [1, 0, 0] },
    { input: 'tristeza', output: [0, 1, 0] },
    { input: 'furioso', output: [0, 0, 1] },
    { input: 'genial', output: [1, 0, 0] },
    { input: 'mal', output: [0, 1, 0] }
];
const emotionResponses = [
    '¡Me alegra saber que estás feliz! 😊',
    'Lamento que te sientas triste. Si necesitas hablar, aquí estoy. 😢',
    'Entiendo que estés enojado. Respira hondo, todo mejora. 😠'
];
async function trainEmotionModel() {
    const xs = tf.tensor2d(emotionTrainingData.map(d => extractEmotionFeatures(d.input)));
    const ys = tf.tensor2d(emotionTrainingData.map(d => d.output));
    emotionModel = tf.sequential();
    emotionModel.add(tf.layers.dense({ units: 12, inputShape: [5], activation: 'relu' }));
    emotionModel.add(tf.layers.dense({ units: 3, activation: 'softmax' }));
    emotionModel.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    await emotionModel.fit(xs, ys, { epochs: 300 });
}
async function predictEmotion(text) {
    if (!emotionModel) return 'Red neuronal de emociones no entrenada.';
    const input = tf.tensor2d([extractEmotionFeatures(text)]);
    const prediction = emotionModel.predict(input);
    const idx = (await prediction.argMax(1).data())[0];
    return emotionResponses[idx];
}

// --- Análisis de sentimiento ---
function simpleSentiment(text) {
    const positivo = [
        "feliz", "contento", "alegre", "genial", "bien", "excelente", "fantástico", "maravilloso", "increíble", "divertido", "positivo"
    ];
    const negativo = [
        "triste", "mal", "deprimido", "enojado", "molesto", "horrible", "terrible", "furioso", "aburrido", "negativo"
    ];
    let score = 0;
    positivo.forEach(p => { if (text.toLowerCase().includes(p)) score++; });
    negativo.forEach(n => { if (text.toLowerCase().includes(n)) score--; });
    if (score > 0) return "positivo";
    if (score < 0) return "negativo";
    return "neutral";
}

// --- Intenciones y comandos ---
const jokes = [
    "¿Por qué el libro de matemáticas estaba triste? ¡Porque tenía demasiados problemas!",
    "¿Qué le dice una pared a otra pared? Nos vemos en la esquina.",
    "¿Por qué los pájaros no usan Facebook? ¡Porque ya tienen Twitter!"
];
function detectIntent(text) {
    const t = text.toLowerCase();
    if (/\b(hola|buenas|saludos|hey|qué tal)\b/.test(t)) return 'greeting';
    if (/\b(adiós|hasta luego|bye|nos vemos)\b/.test(t)) return 'goodbye';
    if (/\b(gracias|thank you)\b/.test(t)) return 'thanks';
    if (/\b(ayuda|help|cómo usar)\b/.test(t)) return 'help';
    if (/\b(hora|tiempo)\b/.test(t)) return 'time';
    if (/\/limpiar/.test(t)) return 'clear';
    if (/\/ayuda/.test(t)) return 'help';
    if (/chiste|cuéntame un chiste|cuentame un chiste/.test(t)) return 'joke';
    if (/quién eres|qué eres|eres una ia|eres un robot/.test(t)) return 'about';
    return null;
}
function handleIntent(intent, userMsg) {
    switch (intent) {
        case 'greeting':
            return Math.random() < 0.3 ? getTimeGreeting() : randomFrom(altGreetings);
        case 'goodbye':
            return randomFrom(altGoodbyes);
        case 'thanks':
            return randomFrom(altThanks);
        case 'help':
            return 'Puedes preguntarme lo que quieras, entrenar redes, o usar comandos como /limpiar, /ayuda, /hora.';
        case 'time':
            return `La hora actual es: ${new Date().toLocaleTimeString()}`;
        case 'clear':
            document.getElementById('chat-box').innerHTML = '';
            conversationHistory = [];
            showNotification('Chat limpiado');
            return '¡Listo! El chat está limpio.';
        case 'joke':
            return randomFrom(jokes);
        case 'about':
            return "¡Soy la IA Testela, tu asistente inteligente basada en JavaScript y TensorFlow.js! 🤖";
        default:
            return null;
    }
}

// --- Visualización de mensajes ---
function appendMessageWithAvatar(text, sender) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message ' + sender;
    msgDiv.style.display = 'flex';
    msgDiv.style.alignItems = 'flex-end';
    msgDiv.style.margin = '8px 0';
    msgDiv.style.maxWidth = '80%';
    msgDiv.style.borderRadius = '18px';
    msgDiv.style.padding = '8px 14px';
    msgDiv.style.background = sender === 'user' ? '#d1e7ff' : '#e9e9e9';
    msgDiv.style.color = '#222';
    msgDiv.style.boxShadow = '0 2px 8px #0001';
    msgDiv.style.marginLeft = sender === 'user' ? 'auto' : '0';
    msgDiv.style.marginRight = sender === 'ia' ? 'auto' : '0';

    const avatar = document.createElement('span');
    avatar.className = 'avatar';
    avatar.textContent = sender === 'user' ? '🧑' : '🤖';
    avatar.style.fontSize = '1.5em';
    avatar.style.marginRight = '8px';
    msgDiv.appendChild(avatar);

    const span = document.createElement('span');
    span.textContent = ' ' + text;
    msgDiv.appendChild(span);

    chatBox.appendChild(msgDiv);
    chatBox.scrollTo({ top: chatBox.scrollHeight, behavior: 'smooth' });
    conversationHistory.push({ sender, text, timestamp: new Date() });
    if (conversationHistory.length > 50) conversationHistory.shift();
}

// --- Animación de "escribiendo..." ---
function showTyping() {
    if (document.getElementById('typing-indicator')) return;
    const typingDiv = document.createElement('div');
    typingDiv.id = 'typing-indicator';
    typingDiv.className = 'message ia';
    typingDiv.style.background = '#e9e9e9';
    typingDiv.style.color = '#888';
    typingDiv.style.fontStyle = 'italic';
    typingDiv.style.margin = '8px 0';
    typingDiv.style.borderRadius = '18px';
    typingDiv.style.padding = '8px 14px';
    typingDiv.innerHTML = '<span class="avatar">🤖</span> <span>Escribiendo...</span>';
    chatBox.appendChild(typingDiv);
    chatBox.scrollTo({ top: chatBox.scrollHeight, behavior: 'smooth' });
}
function hideTyping() {
    const typingDiv = document.getElementById('typing-indicator');
    if (typingDiv) typingDiv.remove();
}

// --- Entrenamiento de modelos al inicio ---
async function startTraining() {
    await trainModel();
    modelReady = true;
    await trainEmotionModel();
    emotionModelReady = true;
}
startTraining();

// --- Inicialización del chat y eventos ---
document.addEventListener('DOMContentLoaded', function() {
    chatBox = document.getElementById('chat-box');
    chatForm = document.getElementById('chat-form');
    userInput = document.getElementById('user-input');
    if (window._testelaChatInit) return;
    window._testelaChatInit = true;

    // Botón para limpiar chat
    const clearBtn = document.createElement('button');
    clearBtn.textContent = '🧹 Limpiar Chat';
    clearBtn.style.position = 'absolute';
    clearBtn.style.top = '10px';
    clearBtn.style.right = '20px';
    clearBtn.style.zIndex = 20;
    clearBtn.onclick = () => {
        chatBox.innerHTML = '';
        conversationHistory = [];
        showNotification('Chat limpiado');
    };
    document.querySelector('.chat-container').appendChild(clearBtn);

    // Botón de tema
    const themeBtn = document.createElement('button');
    themeBtn.textContent = '🌗 Tema';
    themeBtn.style.position = 'absolute';
    themeBtn.style.top = '10px';
    themeBtn.style.left = '20px';
    themeBtn.style.zIndex = 20;
    themeBtn.onclick = toggleTheme;
    document.querySelector('.chat-container').appendChild(themeBtn);

    // Barra de sugerencias rápidas mejorada
    if (!document.querySelector('.quick-bar')) {
        const quickBar = document.createElement('div');
        quickBar.className = 'quick-bar';
        quickBar.style.display = 'flex';
        quickBar.style.gap = '8px';
        quickBar.style.margin = '8px 0';
        const quickSuggestions = [
            { text: '¡Hola!', icon: '👋' },
            { text: '¿Cómo estás?', icon: '😊' },
            { text: 'Cuéntame un chiste', icon: '😂' },
            { text: '¿Qué puedes hacer?', icon: '🤔' },
            { text: 'Estoy feliz', icon: '😃' },
            { text: 'Estoy triste', icon: '😢' },
            { text: 'Gracias', icon: '🙏' },
            { text: '¿Qué hora es?', icon: '⏰' }
        ];
        quickSuggestions.forEach(sug => {
            const btn = document.createElement('button');
            btn.textContent = `${sug.icon} ${sug.text}`;
            btn.style.borderRadius = '16px';
            btn.style.border = '1px solid #bbb';
            btn.style.background = '#fff';
            btn.style.padding = '4px 10px';
            btn.style.cursor = 'pointer';
            btn.onclick = () => {
                userInput.value = sug.text;
                userInput.focus();
            };
            quickBar.appendChild(btn);
        });
        document.querySelector('.chat-container').insertBefore(quickBar, document.getElementById('chat-box'));
    }

    // --- CORRECCIÓN: asegúrate de que appendMessage esté definido globalmente ---
    function appendMessage(text, sender) {
        appendMessageWithAvatar(text, sender);
        if (sender === 'ia' && text !== 'Pensando...') {
            playReceiveSound();
            speak(text);
        }
    }

    // Mensaje de bienvenida
    setTimeout(() => {
        appendMessage('¡Bienvenido a Chat Testela! 😊\nPuedes saludarme, contarme cómo te sientes o preguntarme lo que quieras.', 'ia');
    }, 400);

    // Sugerencia automática si el usuario no escribe en 20 segundos
    let suggestionTimeout;
    function resetSuggestionTimer() {
        if (suggestionTimeout) clearTimeout(suggestionTimeout);
        suggestionTimeout = setTimeout(() => {
            appendMessage('¿Necesitas ayuda? Puedes probar escribiendo: "hola", "estoy feliz" o "adiós".', 'ia');
        }, 20000);
    }
    userInput.addEventListener('input', resetSuggestionTimer);
    chatForm.addEventListener('submit', resetSuggestionTimer);

    // Evento de envío de mensaje principal
    chatForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        const message = userInput.value.trim();
        if (!message) return;
        appendMessage(message, 'user');
        userInput.value = '';
        showTyping();

        // Espera a que los modelos estén listos antes de responder
        async function waitModels() {
            while (!modelReady || !emotionModelReady) {
                await new Promise(res => setTimeout(res, 100));
            }
        }
        await waitModels();

        setTimeout(() => {
            hideTyping();
            appendMessage('Pensando...','ia');
            // 1. Respuesta contextual
            const contextual = contextualResponse(message);
            if (contextual) {
                chatBox.removeChild(chatBox.lastChild);
                appendMessage(contextual, 'ia');
                return;
            }
            // 2. Red de saludos
            predictResponse(message).then(resp => {
                if (resp && resp !== 'Red neuronal no entrenada.') {
                    chatBox.removeChild(chatBox.lastChild);
                    appendMessage(resp, 'ia');
                } else {
                    // 3. Red de emociones
                    predictEmotion(message).then(emoresp => {
                        chatBox.removeChild(chatBox.lastChild);
                        appendMessage(emoresp, 'ia');
                    });
                }
            });
        }, 600 + Math.random() * 600); // Simula tiempo de escritura de la IA
    });
});

// --- Tema oscuro/claro ---
function toggleTheme() {
    document.body.classList.toggle('light-theme');
    showNotification(document.body.classList.contains('light-theme') ? 'Tema claro activado' : 'Tema oscuro activado');
}

// --- Voz (TTS) ---
function speak(text) {
    if (text === 'Pensando...') return;
    if ('speechSynthesis' in window) {
        const utter = new SpeechSynthesisUtterance(text);
        utter.lang = 'es-ES';
        window.speechSynthesis.speak(utter);
    }
}