async function classifyText() {
    // 1. Recupera i valori dall'HTML
    const textInput = document.getElementById('code-input').value;
    const language = document.getElementById('language').value;
    const modelType = document.getElementById('model_type').value;
    const outputArea = document.getElementById('output-content');
    const resultsContainer = document.getElementById('results-area');
    const btn = document.getElementById('btn-classify');

    // Controllo base
    if (!textInput.trim()) {
        alert("Inserisci del testo prima di procedere.");
        return;
    }

    // 2. Prepara l'interfaccia (Loading state)
    btn.disabled = true;
    btn.innerText = "Elaborazione in corso...";
    outputArea.innerHTML = ""; // Pulisci risultati precedenti
    resultsContainer.style.display = "block";

    // 3. Prepara i dati per l'API (JSON)
    const payload = {
        texts: [textInput], // L'API si aspetta una lista
        language: language,
        model_type: modelType,
        feature_type: "embeddings" // Default richiesto
    };

    try {
        // 4. Effettua la chiamata all'API locale
        const response = await fetch('http://cirillinet.ddns.net:9000/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            throw new Error(`Errore API: ${response.statusText}`);
        }

        const data = await response.json();

        // 5. Mostra i risultati
        displayResults(data);

    } catch (error) {
        outputArea.innerHTML = `<p style="color: red;">Si è verificato un errore: ${error.message}. <br>Assicurati che l'API sia attiva su porta 9000.</p>`;
    } finally {
        // Ripristina il bottone
        btn.disabled = false;
        btn.innerText = "Analizza Testo";
    }
}

function displayResults(data) {
    const outputArea = document.getElementById('output-content');
    
    // data.results è una lista, prendiamo il primo elemento perché abbiamo inviato un solo testo
    const result = data.results[0]; 
    
    if (result.labels.length === 0) {
        outputArea.innerHTML = `<div class="result-card"><span class="no-labels">Nessuna etichetta rilevata.</span></div>`;
        return;
    }

    // Crea le "badge" per le etichette
    let badgesHtml = result.labels.map(label => 
        `<span class="label-tag">${label}</span>`
    ).join('');

    outputArea.innerHTML = `
        <div class="result-card">
            <div><strong>Etichette predette:</strong></div>
            <div class="labels-container">
                ${badgesHtml}
            </div>
            <div style="margin-top: 10px; font-size: 0.8rem; color: #666;">
                Modello: ${data.model_used} | Lingua: ${data.language}
            </div>
        </div>
    `;
}