// ============================================
// GenePredict - Frontend JavaScript
// ============================================

// Show/hide sections
function showSection(sectionId) {
    // Hide all sections
    document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
    
    // Show selected section
    document.getElementById(sectionId).classList.add('active');
    
    // Update nav
    document.querySelectorAll('nav a').forEach(a => a.classList.remove('active'));
    event.target.classList.add('active');
}

// Mode toggle
function setMode(mode) {
    document.querySelectorAll('.mode-btn').forEach(btn => btn.classList.remove('active'));
    event.target.classList.add('active');
    
    const randomControls = document.getElementById('random-controls');
    if (mode === 'random') {
        randomControls.classList.remove('hidden');
    } else {
        randomControls.classList.add('hidden');
    }
}

// Load random parents from dataset
async function loadRandomParents() {
    try {
        const response = await fetch('/api/random_parents');
        const data = await response.json();
        
        // Populate Parent 1
        document.getElementById('p1-chrom').value = data.parent1.chrom;
        document.getElementById('p1-pos').value = Math.round(data.parent1.pos);
        document.getElementById('p1-ref').value = data.parent1.ref;
        document.getElementById('p1-alt').value = data.parent1.alt;
        
        // Populate Parent 2
        document.getElementById('p2-chrom').value = data.parent2.chrom;
        document.getElementById('p2-pos').value = Math.round(data.parent2.pos);
        document.getElementById('p2-ref').value = data.parent2.ref;
        document.getElementById('p2-alt').value = data.parent2.alt;
        
        // Show notification
        showNotification('Random parents loaded from dataset!');
        
    } catch (error) {
        console.error('Error loading random parents:', error);
        showNotification('Error loading random parents', 'error');
    }
}

// Predict newborn risk
async function predictNewborn() {
    const inheritance = document.querySelector('input[name="inheritance"]:checked').value;
    
    const parent1 = {
        chrom: document.getElementById('p1-chrom').value,
        pos: document.getElementById('p1-pos').value,
        ref: document.getElementById('p1-ref').value,
        alt: document.getElementById('p1-alt').value
    };
    
    const parent2 = {
        chrom: document.getElementById('p2-chrom').value,
        pos: document.getElementById('p2-pos').value,
        ref: document.getElementById('p2-ref').value,
        alt: document.getElementById('p2-alt').value
    };
    
    try {
        const response = await fetch('/api/predict_parents', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ parent1, parent2, inheritance })
        });
        
        const data = await response.json();
        
        if (data.error) {
            showNotification(data.error, 'error');
            return;
        }
        
        displayResults(data);
        
    } catch (error) {
        console.error('Prediction error:', error);
        showNotification('Prediction failed. Please try again.', 'error');
    }
}

// Display results
function displayResults(data) {
    const resultsSection = document.getElementById('results');
    resultsSection.classList.remove('hidden');
    
    // Parent 1 result
    const p1Result = document.getElementById('result-p1');
    p1Result.querySelector('.result-content').innerHTML = createParentResultHTML(data.parent1);
    
    // Parent 2 result
    const p2Result = document.getElementById('result-p2');
    p2Result.querySelector('.result-content').innerHTML = createParentResultHTML(data.parent2);
    
    // Newborn result
    const newbornResult = document.getElementById('newborn-result');
    newbornResult.querySelector('.risk-content').innerHTML = createNewbornResultHTML(data.newborn_risk, data.inheritance);
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

function createParentResultHTML(parent) {
    const labelClass = parent.prediction === 1 ? 'pathogenic' : 'benign';
    const confidenceColor = parent.prediction === 1 ? '#ef4444' : '#22c55e';
    
    return `
        <div class="result-label ${labelClass}">${parent.label}</div>
        <div class="genotype-info">
            <span class="info-label">Genotype:</span> 
            <span class="info-value">${parent.genotype}</span>
        </div>
        <div class="genotype-desc">${parent.genotype_desc}</div>
        <div class="confidence-info">
            <span>Confidence: ${parent.confidence.toFixed(1)}%</span>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: ${parent.confidence}%; background: ${confidenceColor};"></div>
            </div>
        </div>
    `;
}

function createNewbornResultHTML(risk, inheritance) {
    const affectedRisk = risk.affected || 0;
    const riskLevel = affectedRisk < 25 ? 'low' : (affectedRisk < 50 ? 'medium' : 'high');
    
    let html = `
        <div class="risk-status">
            <span class="status-badge ${riskLevel}">${risk.status}</span>
        </div>
        <div class="risk-meter">
            <div class="risk-fill ${riskLevel}" style="width: ${affectedRisk}%;"></div>
        </div>
        <div class="risk-percentage">${affectedRisk}% Risk of Affected Child</div>
    `;
    
    if (inheritance === 'recessive') {
        html += `
            <div class="risk-details">
                <div class="risk-item">
                    <div class="value" style="color: #ef4444;">${risk.affected || 0}%</div>
                    <div class="label">Affected</div>
                </div>
                <div class="risk-item">
                    <div class="value" style="color: #f59e0b;">${risk.carrier || 0}%</div>
                    <div class="label">Carrier</div>
                </div>
                <div class="risk-item">
                    <div class="value" style="color: #22c55e;">${risk.normal || 0}%</div>
                    <div class="label">Normal</div>
                </div>
            </div>
        `;
    } else {
        html += `
            <div class="risk-details">
                <div class="risk-item">
                    <div class="value" style="color: #ef4444;">${risk.affected || 0}%</div>
                    <div class="label">Affected</div>
                </div>
                <div class="risk-item">
                    <div class="value" style="color: #22c55e;">${risk.normal || 0}%</div>
                    <div class="label">Normal</div>
                </div>
            </div>
        `;
    }
    
    return html;
}

// Notification system
function showNotification(message, type = 'success') {
    // Remove existing notification
    const existing = document.querySelector('.notification');
    if (existing) existing.remove();
    
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.innerHTML = message;
    notification.style.cssText = `
        position: fixed;
        top: 100px;
        right: 20px;
        padding: 1rem 1.5rem;
        background: ${type === 'error' ? '#ef4444' : '#22c55e'};
        color: white;
        border-radius: 8px;
        font-weight: 500;
        z-index: 1000;
        animation: slideIn 0.3s ease;
    `;
    
    document.body.appendChild(notification);
    
    setTimeout(() => {
        notification.remove();
    }, 3000);
}

// Load stats on page load
document.addEventListener('DOMContentLoaded', async () => {
    try {
        const response = await fetch('/api/dataset_stats');
        const stats = await response.json();
        
        const statTotal = document.getElementById('stat-total');
        if (statTotal) {
            statTotal.textContent = (stats.total / 1000000).toFixed(1) + 'M+';
        }
    } catch (error) {
        console.log('Could not load stats');
    }
});

// Add slide-in animation style
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100px); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    .status-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 20px;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .status-badge.low { background: rgba(34, 197, 94, 0.2); color: #22c55e; }
    .status-badge.medium { background: rgba(245, 158, 11, 0.2); color: #f59e0b; }
    .status-badge.high { background: rgba(239, 68, 68, 0.2); color: #ef4444; }
    .risk-percentage {
        font-size: 1.25rem;
        font-weight: 600;
        margin-top: 0.5rem;
    }
    .genotype-info {
        margin-bottom: 0.5rem;
    }
    .info-label {
        color: #a0a0b0;
    }
    .info-value {
        font-weight: 600;
        margin-left: 0.5rem;
    }
    .genotype-desc {
        color: #666680;
        font-size: 0.875rem;
        margin-bottom: 1rem;
    }
    .confidence-info {
        margin-top: 1rem;
    }
`;
document.head.appendChild(style);
