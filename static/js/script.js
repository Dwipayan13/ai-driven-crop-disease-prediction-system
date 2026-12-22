// JavaScript for AI Crop Disease Predictor

document.addEventListener('DOMContentLoaded', function () {
    // Initialize the application
    initializeApp();
    setupWebcamEventListeners();
});

let webcamStream = null;

// Store selected image(s) for file-picker, drag-drop, and multi-photo fusion (up to 3)
let selectedImageFile = null;
let selectedImageName = 'uploaded-image.jpg';
let selectedImageFiles = [];
let selectedImagePreviews = [];
let isPredicting = false;
let lastAnalyzedImageSrc = '';
let lastAnalyzedImageName = '';
let lastPredictionContext = null;
let lastPredictionResult = null;
let chatHistory = [];
let loadingShowTimer = null;
let loadingRevealTimer = null;
let resultsShowTimer = null;
let resultsRevealTimer = null;
let previewRevealTimer = null;

function uiT(key, fallback) {
    return (window.CropI18n && typeof window.CropI18n.t === 'function')
        ? window.CropI18n.t(key, fallback)
        : (fallback || key);
}

function escapeHtml(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function clearPendingUiTimers() {
    [loadingShowTimer, loadingRevealTimer, resultsShowTimer, resultsRevealTimer, previewRevealTimer].forEach(id => {
        if (id !== null) clearTimeout(id);
    });
    loadingShowTimer = null;
    loadingRevealTimer = null;
    resultsShowTimer = null;
    resultsRevealTimer = null;
    previewRevealTimer = null;
}

function revealProgressiveSections(container) {
    if (!container) return;
    const revealSections = Array.from(container.querySelectorAll('.progressive-section'));
    revealSections.forEach((el, idx) => {
        setTimeout(() => el.classList.add('is-visible'), idx * 120);
    });
}

function restorePreviewAfterError() {
    const imagePreview = document.getElementById('imagePreview');
    const uploadArea = document.getElementById('uploadArea');
    const results = document.getElementById('results');
    if (selectedImageFile && imagePreview) {
        imagePreview.classList.remove('d-none');
        imagePreview.style.opacity = '1';
        imagePreview.style.transform = '';
        if (uploadArea) uploadArea.classList.add('d-none');
        if (results) results.classList.add('d-none');
    }
}

function initializeApp() {
    // Initialize accessibility display preferences & language
    setupAccessibilityControls();
    setupLanguageControls();
    setupAgriBot();
    setupDiseaseLibrary();
    setupFeedbackSystem();
    setupAuthAndHistory();

    // Set up event listeners
    setupEventListeners();

    // Initialize workspace tabs & floating drawer
    setupWorkspaceTabs();

    // Initialize drag and drop functionality
    initializeDragAndDrop();

    setupBackToTop();
    updatePredictReadiness(false, 'Upload a leaf image to start analysis');

    // Keep plant-name option user-controlled
}

function setupAccessibilityControls() {
    const contrastBtn = document.getElementById('toggleContrastBtn');
    const largeTextBtn = document.getElementById('toggleLargeTextBtn');

    const applyPrefs = () => {
        const highContrast = localStorage.getItem('cropAiHighContrast') === '1';
        const largeText = localStorage.getItem('cropAiLargeText') === '1';
        document.body.classList.toggle('high-contrast', highContrast);
        document.body.classList.toggle('large-text', largeText);
        if (contrastBtn) {
            contrastBtn.classList.toggle('active', highContrast);
            contrastBtn.setAttribute('aria-pressed', String(highContrast));
        }
        if (largeTextBtn) {
            largeTextBtn.classList.toggle('active', largeText);
            largeTextBtn.setAttribute('aria-pressed', String(largeText));
        }
    };

    applyPrefs();

    if (contrastBtn) {
        contrastBtn.addEventListener('click', () => {
            const next = localStorage.getItem('cropAiHighContrast') !== '1';
            localStorage.setItem('cropAiHighContrast', next ? '1' : '0');
            applyPrefs();
        });
    }

    if (largeTextBtn) {
        largeTextBtn.addEventListener('click', () => {
            const next = localStorage.getItem('cropAiLargeText') !== '1';
            localStorage.setItem('cropAiLargeText', next ? '1' : '0');
            applyPrefs();
        });
    }
}

function stopSpeechSummary() {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        try {
            window.speechSynthesis.cancel();
        } catch (_e) {
            // ignore
        }
    }
    const readBtn = document.getElementById('readAloudBtn');
    if (readBtn) {
        readBtn.dataset.speaking = 'false';
        readBtn.setAttribute('aria-pressed', 'false');
        readBtn.innerHTML = `<i class="fas fa-volume-up me-1" aria-hidden="true"></i>${escapeHtml(uiT('btn_read_aloud', 'Read Aloud'))}`;
    }
}

function pickSpeechVoice(locale) {
    if (typeof window === 'undefined' || !('speechSynthesis' in window) || typeof window.speechSynthesis.getVoices !== 'function') {
        return null;
    }
    const voices = window.speechSynthesis.getVoices() || [];
    if (!voices.length || !locale) return null;
    const norm = locale.toLowerCase();
    const base = norm.split('-')[0];
    return voices.find(v => (v.lang || '').toLowerCase() === norm)
        || voices.find(v => (v.lang || '').toLowerCase().startsWith(base + '-'))
        || voices.find(v => (v.lang || '').toLowerCase() === base)
        || null;
}

function toggleSpeechSummary(summaryText) {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
        showAlert(uiT('speech_not_supported', 'Read Aloud is not supported in this browser.'), 'info');
        return;
    }
    const readBtn = document.getElementById('readAloudBtn');
    const isSpeaking = readBtn && readBtn.dataset.speaking === 'true';
    if (isSpeaking) {
        stopSpeechSummary();
        return;
    }
    stopSpeechSummary();
    try {
        const utterance = new SpeechSynthesisUtterance(summaryText);
        if (window.CropI18n && typeof window.CropI18n.getSpeechLocale === 'function') {
            const locale = window.CropI18n.getSpeechLocale();
            utterance.lang = locale;
            const voice = pickSpeechVoice(locale);
            if (voice) utterance.voice = voice;
        }
        utterance.rate = 0.96;
        utterance.onend = () => stopSpeechSummary();
        utterance.onerror = () => stopSpeechSummary();
        if (readBtn) {
            readBtn.dataset.speaking = 'true';
            readBtn.setAttribute('aria-pressed', 'true');
            readBtn.innerHTML = `<i class="fas fa-stop me-1" aria-hidden="true"></i>${escapeHtml(uiT('btn_stop_reading', 'Stop Reading'))}`;
        }
        window.speechSynthesis.speak(utterance);
    } catch (_e) {
        stopSpeechSummary();
    }
}

function updatePredictReadiness(isReady, message = '') {
    const hint = document.getElementById('predictStatusHint');
    const predictBtn = document.getElementById('predictBtn');
    if (hint) {
        const cls = isReady ? 'status-ready' : (isPredicting ? 'status-busy' : 'status-idle');
        const text = message || (isReady ? 'Image ready for analysis' : 'Upload a leaf image to start analysis');
        hint.innerHTML = `<span class="status-pill ${cls}">${text}</span>`;
    }
    if (predictBtn) {
        predictBtn.disabled = !isReady || isPredicting;
    }
}

function setPredictBusy(busy) {
    isPredicting = busy;
    const predictBtn = document.getElementById('predictBtn');
    const hasImage = !!selectedImageFile;
    if (predictBtn) {
        predictBtn.disabled = busy || !hasImage;
        predictBtn.innerHTML = busy
            ? '<i class="fas fa-spinner fa-spin me-2"></i>Analyzing...'
            : '<i class="fas fa-brain me-2"></i>Predict Disease';
    }
    updatePredictReadiness(hasImage, busy ? 'Analyzing image...' : (hasImage ? 'Image ready for analysis' : 'Upload a leaf image to start analysis'));
}

function setupWebcamEventListeners() {
    const btnModeUpload = document.getElementById('btnModeUpload');
    const btnModeCamera = document.getElementById('btnModeCamera');
    const uploadArea = document.getElementById('uploadArea');
    const webcamArea = document.getElementById('webcamArea');
    
    if(btnModeUpload && btnModeCamera) {
        btnModeUpload.addEventListener('click', () => {
            btnModeUpload.classList.replace('btn-outline-success', 'btn-success');
            btnModeCamera.classList.replace('btn-success', 'btn-outline-success');
            btnModeUpload.setAttribute('aria-pressed', 'true');
            btnModeCamera.setAttribute('aria-pressed', 'false');
            uploadArea.classList.remove('d-none');
            webcamArea.classList.add('d-none');
            stopWebcam();
        });
        
        btnModeCamera.addEventListener('click', () => {
            btnModeCamera.classList.replace('btn-outline-success', 'btn-success');
            btnModeUpload.classList.replace('btn-success', 'btn-outline-success');
            btnModeCamera.setAttribute('aria-pressed', 'true');
            btnModeUpload.setAttribute('aria-pressed', 'false');
            webcamArea.classList.remove('d-none');
            uploadArea.classList.add('d-none');
        });
    }

    const startWebcamBtn = document.getElementById('startWebcamBtn');
    const stopWebcamBtn = document.getElementById('stopWebcamBtn');
    const captureWebcamBtn = document.getElementById('captureWebcamBtn');

    if(startWebcamBtn) startWebcamBtn.addEventListener('click', startWebcam);
    if(stopWebcamBtn) stopWebcamBtn.addEventListener('click', stopWebcam);
    if(captureWebcamBtn) captureWebcamBtn.addEventListener('click', capturePhoto);
}

async function startWebcam() {
    const video = document.getElementById('webcamVideo');
    const container = document.getElementById('webcamContainer');
    const prompt = document.getElementById('webcamStartPrompt');
    const controls = document.getElementById('webcamControls');
    const startWebcamBtn = document.getElementById('startWebcamBtn');
    if (startWebcamBtn) {
        startWebcamBtn.innerHTML = '<i class="fas fa-spinner fa-spin me-1"></i> Starting...';
        startWebcamBtn.disabled = true;
    }
    
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        if (startWebcamBtn) {
            startWebcamBtn.innerHTML = '<i class="fas fa-power-off me-1"></i> Start Camera';
            startWebcamBtn.disabled = false;
        }
        showAlert("Camera API is missing! This usually means you are not using https:// or your browser is too old.", "danger");
        return;
    }
    
    try {
        try {
            webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } } });
        } catch (_primaryErr) {
            // Desktop/laptop fallback when environment-facing camera is not available.
            webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
        }
        video.srcObject = webcamStream;
        
        // Some browsers require explicit play
        try {
            await video.play();
        } catch (e) {
            console.log("Could not auto-play", e);
        }
        
        prompt.classList.add('d-none');
        container.classList.remove('d-none');
        controls.classList.remove('d-none');
        controls.classList.add('d-flex');
        if (startWebcamBtn) {
            startWebcamBtn.innerHTML = '<i class="fas fa-power-off me-1"></i> Start Camera';
            startWebcamBtn.disabled = false;
        }
    } catch (err) {
        if (startWebcamBtn) {
            startWebcamBtn.innerHTML = '<i class="fas fa-power-off me-1"></i> Start Camera';
            startWebcamBtn.disabled = false;
        }
        console.error("Error accessing webcam: ", err);
        try {
            showAlert(`Camera error (${err.name}): ${err.message}. Please check permissions and ensure HTTPS is used.`, "danger");
        } catch(e) {
            alert(`Camera error: ${err.message}`);
        }
        
        // Final fallback alert if needed
        setTimeout(() => {
            if(document.querySelectorAll('.alert-custom').length === 0) {
                alert("Could not access camera. Please check browser permissions and try again.");
            }
        }, 500);
    }
}

function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
    }
    
    const container = document.getElementById('webcamContainer');
    const prompt = document.getElementById('webcamStartPrompt');
    const controls = document.getElementById('webcamControls');
    const startWebcamBtn = document.getElementById('startWebcamBtn');
    
    if(container) container.classList.add('d-none');
    if(prompt) prompt.classList.remove('d-none');
    if(controls) {
        controls.classList.remove('d-flex');
        controls.classList.add('d-none');
    }
    if (startWebcamBtn) {
        startWebcamBtn.innerHTML = '<i class="fas fa-power-off me-1"></i> Start Camera';
        startWebcamBtn.disabled = false;
    }
}

function capturePhoto() {
    const video = document.getElementById('webcamVideo');
    const canvas = document.getElementById('webcamCanvas');
    
    if (!webcamStream || !video || !video.videoWidth || !video.videoHeight) {
        showAlert('Camera stream is not ready yet. Please wait a moment and try again.', 'warning');
        return;
    }
    
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    
    canvas.toBlob((blob) => {
        if (!blob) {
            showAlert('Could not capture photo from camera. Please try again.', 'warning');
            return;
        }
        const file = new File([blob], "webcam-capture.jpg", { type: "image/jpeg" });
        stopWebcam();
        
        // Switch tabs back to "Upload Image" so the preview shows in the right container
        const btnModeUpload = document.getElementById('btnModeUpload');
        if(btnModeUpload) btnModeUpload.click();
        
        handleFile(file);
    }, 'image/jpeg', 0.95);
}

function setupEventListeners() {
    const imageInput = document.getElementById('imageInput');
    const uploadArea = document.getElementById('uploadArea');
    const chooseImageBtn = document.getElementById('chooseImageBtn');
    const predictBtn = document.getElementById('predictBtn');
    const changeImageBtn = document.getElementById('changeImageBtn');
    const knowPlantName = document.getElementById('knowPlantName');
    const plantNameInput = document.getElementById('plantNameInput');
    const plantTypeInput = document.getElementById('plantType');

    // Image input change event
    if (imageInput) imageInput.addEventListener('change', handleImageSelect);

    // Predict button click event
    if (predictBtn) predictBtn.addEventListener('click', handlePrediction);

    // Change image button click event
    if (changeImageBtn) changeImageBtn.addEventListener('click', resetUpload);

    const addMoreImagesBtn = document.getElementById('addMoreImagesBtn');
    if (addMoreImagesBtn && imageInput) {
        addMoreImagesBtn.addEventListener('click', (e) => {
            e.preventDefault();
            if (selectedImageFiles.length >= 3) {
                showAlert('Maximum 3 leaf photos can be combined per scan.', 'info');
                return;
            }
            imageInput.click();
        });
    }

    // Attach plantType listeners once (avoids duplicate listeners on checkbox toggle)
    if (plantTypeInput) {
        plantTypeInput.addEventListener('focus', showPlantSuggestions);
        plantTypeInput.addEventListener('blur', hidePlantSuggestions);
        plantTypeInput.addEventListener('input', filterPlantSuggestions);
    }

    // Plant name checkbox event
    if (knowPlantName && plantNameInput) {
        knowPlantName.addEventListener('change', function () {
            if (this.checked) {
                plantNameInput.classList.remove('d-none');
                // Add smooth animation
                plantNameInput.style.opacity = '0';
                plantNameInput.style.transform = 'translateY(-10px)';
                setTimeout(() => {
                    plantNameInput.style.transition = 'all 0.3s ease';
                    plantNameInput.style.opacity = '1';
                    plantNameInput.style.transform = 'translateY(0)';
                }, 100);
            } else {
                plantNameInput.style.transition = 'all 0.3s ease';
                plantNameInput.style.opacity = '0';
                plantNameInput.style.transform = 'translateY(-10px)';
                setTimeout(() => {
                    plantNameInput.classList.add('d-none');
                }, 300);
            }
        });
    }

    // Delegated actions inside prediction results (feedback + read-aloud)
    const predictionResult = document.getElementById('predictionResult');
    if (predictionResult) {
        predictionResult.addEventListener('click', function (e) {
            const feedbackBtn = e.target.closest('.feedback-btn');
            if (feedbackBtn && !feedbackBtn.disabled) {
                const isCorrect = feedbackBtn.dataset.correct === 'true';
                const bar = document.getElementById('feedbackBar');
                const prediction = feedbackBtn.dataset.prediction || bar?.dataset.prediction || '';
                const displayName = bar?.dataset.displayName || '';
                const confidence = parseFloat(feedbackBtn.dataset.confidence || bar?.dataset.confidence || '0') || 0;
                const imagesCount = parseInt(bar?.dataset.images || '1', 10) || 1;
                if (isCorrect) {
                    submitPredictionFeedback({
                        isCorrect: true,
                        prediction,
                        displayName,
                        confidence,
                        imagesAnalyzed: imagesCount,
                        clickedBtn: feedbackBtn
                    });
                } else {
                    const tray = document.getElementById('feedbackCorrectionTray');
                    if (tray) {
                        tray.classList.remove('d-none');
                        const inp = document.getElementById('feedbackExpectedInput');
                        if (inp) inp.focus();
                    }
                }
                return;
            }
            if (e.target.closest('#submitCorrectionBtn')) {
                const bar = document.getElementById('feedbackBar');
                const noBtn = bar ? bar.querySelector('.feedback-btn[data-correct="false"]') : null;
                submitPredictionFeedback({
                    isCorrect: false,
                    prediction: bar?.dataset.prediction || '',
                    displayName: bar?.dataset.displayName || '',
                    confidence: parseFloat(bar?.dataset.confidence || '0') || 0,
                    imagesAnalyzed: parseInt(bar?.dataset.images || '1', 10) || 1,
                    expectedLabel: document.getElementById('feedbackExpectedInput')?.value.trim() || null,
                    notes: document.getElementById('feedbackNotesInput')?.value.trim() || null,
                    clickedBtn: noBtn
                });
                return;
            }
            if (e.target.closest('#cancelCorrectionBtn')) {
                const tray = document.getElementById('feedbackCorrectionTray');
                if (tray) tray.classList.add('d-none');
                return;
            }
            const readBtn = e.target.closest('#readAloudBtn');
            if (readBtn) {
                toggleSpeechSummary(readBtn.dataset.summary || '');
            }
        });
    }

    // Keyboard accessibility for upload dropzone (Enter or Space triggers file picker)
    if (uploadArea && imageInput) {
        uploadArea.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                if (e.target.closest('button, input, a, label')) return;
                e.preventDefault();
                imageInput.click();
            }
        });
    }

    // Close plant suggestions when pressing Escape on plantType or suggestion buttons
    const plantSuggestions = document.getElementById('plantSuggestions');
    if (plantSuggestions) {
        plantSuggestions.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                plantSuggestions.classList.add('d-none');
                if (plantTypeInput) plantTypeInput.focus();
            }
        });
        plantSuggestions.addEventListener('focusout', () => {
            setTimeout(() => {
                const active = document.activeElement;
                if (active !== plantTypeInput && !plantSuggestions.contains(active)) {
                    plantSuggestions.classList.add('d-none');
                }
            }, 150);
        });
    }
    if (plantTypeInput) {
        plantTypeInput.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && plantSuggestions) {
                plantSuggestions.classList.add('d-none');
            }
        });
    }

    // Plant suggestion buttons
    document.addEventListener('click', function (e) {
        if (e.target.classList.contains('plant-suggestion')) {
            const plantType = document.getElementById('plantType');
            if (plantType) {
                plantType.value = e.target.dataset.plant;
                plantType.style.transform = 'scale(1.05)';
                setTimeout(() => {
                    plantType.style.transform = 'scale(1)';
                }, 200);
                hidePlantSuggestions();
            }
        }
    });

    if (chooseImageBtn && imageInput) {
        chooseImageBtn.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            imageInput.click();
        });
    }

    // Upload area click event
    uploadArea.addEventListener('click', (e) => {
        if (!document.getElementById('imagePreview').classList.contains('d-none')) {
            return;
        }
        // Prevent duplicate file-dialog triggers when clicking interactive
        // elements inside upload area (button/input/links).
        const interactive = e.target.closest('button, input, a, label');
        if (interactive) {
            return;
        }
        imageInput.click();
    });
}

let activeWorkspace = 'main';
let agribotSideOpen = false;

function dockAgriBotTo(hostId) {
    const assistant = document.getElementById('assistant');
    const predictCol = document.getElementById('predictCol');
    const predictHost = document.getElementById('predictSideHost');
    const libraryCol = document.getElementById('libraryCol');
    const libraryHost = document.getElementById('librarySideHost');
    const fab = document.getElementById('agribotFab');

    if (predictHost) predictHost.classList.add('d-none');
    if (libraryHost) libraryHost.classList.add('d-none');
    if (predictCol) {
        predictCol.className = 'col-lg-10 col-xl-8';
    }
    if (libraryCol) {
        libraryCol.className = 'col-lg-10 col-xl-9';
    }

    if (!agribotSideOpen || !assistant) {
        if (assistant) assistant.classList.add('d-none');
        if (fab) fab.classList.remove('d-none');
        return;
    }

    const host = document.getElementById(hostId);
    if (!host) return;

    if (hostId === 'predictSideHost' && predictCol) {
        predictCol.className = 'col-lg-7 col-xl-7';
    } else if (hostId === 'librarySideHost' && libraryCol) {
        libraryCol.className = 'col-lg-7 col-xl-7';
    }

    host.appendChild(assistant);
    host.classList.remove('d-none');
    assistant.classList.remove('d-none');
    if (fab) fab.classList.add('d-none');
}

function switchWorkspace(targetName, updateHash = true) {
    const raw = (targetName || 'home').trim();
    const mainLanding = document.getElementById('mainLandingView');
    const libraryEl = document.getElementById('library');

    const navCollapse = document.getElementById('navbarNav');
    if (navCollapse && navCollapse.classList.contains('show') && window.bootstrap?.Collapse) {
        window.bootstrap.Collapse.getOrCreateInstance(navCollapse, { toggle: false }).hide();
    }

    if (raw === 'assistant') {
        openAgriBotDrawer();
        return;
    }

    if (raw === 'library') {
        activeWorkspace = 'library';
        if (mainLanding) mainLanding.classList.add('workspace-pane-hidden');
        if (libraryEl) libraryEl.classList.remove('workspace-pane-hidden');
        dockAgriBotTo('librarySideHost');
        updateActiveNavPill('library');
        if (updateHash && window.history && window.history.replaceState) {
            window.history.replaceState(null, '', '#library');
        }
        window.scrollTo({ top: 0, behavior: 'smooth' });
        return;
    }

    // Main page: Home + Predict + About together
    activeWorkspace = 'main';
    if (mainLanding) mainLanding.classList.remove('workspace-pane-hidden');
    if (libraryEl) libraryEl.classList.add('workspace-pane-hidden');
    dockAgriBotTo('predictSideHost');

    const sectionId = ['home', 'predict', 'about'].includes(raw) ? raw : 'home';
    updateActiveNavPill(sectionId);
    if (updateHash && window.history && window.history.replaceState) {
        window.history.replaceState(null, '', `#${sectionId}`);
    }

    const targetEl = document.getElementById(sectionId);
    if (sectionId === 'home') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
    } else if (targetEl) {
        targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function updateActiveNavPill(activeId) {
    document.querySelectorAll('.navbar-nav .nav-link[href^="#"], .db-nav-btn[href^="#"]').forEach(link => {
        const hrefId = (link.getAttribute('href') || '').replace('#', '').trim();
        link.classList.toggle('active-nav', hrefId === activeId);
    });
}

function openAgriBotDrawer() {
    agribotSideOpen = true;
    const targetHostId = activeWorkspace === 'library' ? 'librarySideHost' : 'predictSideHost';
    dockAgriBotTo(targetHostId);

    if (activeWorkspace === 'main') {
        const predictEl = document.getElementById('predict');
        if (predictEl && window.scrollY < (predictEl.offsetTop - 120)) {
            predictEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    }

    setTimeout(() => {
        const container = document.getElementById('chatMessages');
        const chatInput = document.getElementById('chatInput');
        if (container) container.scrollTop = container.scrollHeight;
        if (chatInput) chatInput.focus();
    }, 120);
}

function closeAgriBotDrawer(skipFocus = false) {
    const wasOpen = agribotSideOpen;
    agribotSideOpen = false;
    dockAgriBotTo(activeWorkspace === 'library' ? 'librarySideHost' : 'predictSideHost');
    const fab = document.getElementById('agribotFab');
    if (wasOpen && !skipFocus && fab) {
        fab.focus();
    }
}

function setupWorkspaceTabs() {
    const navAgriBotLink = document.getElementById('navAgriBotLink');
    if (navAgriBotLink) {
        navAgriBotLink.addEventListener('click', (e) => {
            e.preventDefault();
            const navCollapse = document.getElementById('navbarNav');
            if (navCollapse && navCollapse.classList.contains('show') && window.bootstrap?.Collapse) {
                window.bootstrap.Collapse.getOrCreateInstance(navCollapse, { toggle: false }).hide();
            }
            if (agribotSideOpen) {
                closeAgriBotDrawer(true);
            } else {
                openAgriBotDrawer();
            }
        });
    }

    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        if (anchor.id === 'navAgriBotLink') return;
        anchor.addEventListener('click', function (e) {
            const href = (this.getAttribute('href') || '').trim();
            const targetName = (this.getAttribute('data-view-target') || href.replace('#', '')).trim();
            if (['home', 'predict', 'library', 'about', 'assistant'].includes(targetName)) {
                e.preventDefault();
                switchWorkspace(targetName, true);
            }
        });
    });

    const fab = document.getElementById('agribotFab');
    if (fab) {
        fab.addEventListener('click', openAgriBotDrawer);
    }

    const closeBtn = document.getElementById('closeChatDrawerBtn');
    if (closeBtn) {
        closeBtn.addEventListener('click', () => closeAgriBotDrawer(false));
    }

    // Highlight Home / Predict / About cleanly while scrolling the main page
    window.addEventListener('scroll', () => {
        if (activeWorkspace !== 'main') return;
        const sections = ['home', 'predict', 'about'].map(id => document.getElementById(id)).filter(Boolean);
        let current = 'home';
        for (const sec of sections) {
            if (window.scrollY + 140 >= sec.offsetTop) {
                current = sec.id;
            }
        }
        updateActiveNavPill(current);
    });

    const initialHash = (window.location.hash || '').replace('#', '').trim();
    if (initialHash === 'assistant') {
        switchWorkspace('predict', false);
        openAgriBotDrawer();
    } else if (['predict', 'library', 'about', 'home'].includes(initialHash)) {
        switchWorkspace(initialHash, false);
    } else {
        switchWorkspace('home', false);
    }

    window.addEventListener('hashchange', () => {
        const nextHash = (window.location.hash || '').replace('#', '').trim();
        if (nextHash === 'assistant') {
            openAgriBotDrawer();
        } else if (['home', 'predict', 'library', 'about'].includes(nextHash)) {
            switchWorkspace(nextHash, false);
        }
    });
}

function initializeSmoothScrolling() {}
function setupFallbackNavigation() {}
function setupActiveNavState() {}

function initializeDragAndDrop() {
    const uploadArea = document.getElementById('uploadArea');

    // Prevent default drag behaviors
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, preventDefaults, false);
        document.body.addEventListener(eventName, preventDefaults, false);
    });

    // Highlight drop area when item is dragged over it
    ['dragenter', 'dragover'].forEach(eventName => {
        uploadArea.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, unhighlight, false);
    });

    // Handle dropped files
    uploadArea.addEventListener('drop', handleDrop, false);
}

function setupBackToTop() {
    const btn = document.getElementById('backToTopBtn');
    if (!btn) return;

    const toggle = () => {
        if (window.scrollY > 350) {
            btn.style.display = 'inline-flex';
        } else {
            btn.style.display = 'none';
        }
    };

    window.addEventListener('scroll', toggle);
    toggle();

    btn.addEventListener('click', () => {
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });
}

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

function highlight(e) {
    document.getElementById('uploadArea').classList.add('dragover');
}

function unhighlight(e) {
    document.getElementById('uploadArea').classList.remove('dragover');
}

function handleDrop(e) {
    const dt = e.dataTransfer;
    const files = dt.files;

    if (files.length > 0) {
        handleFiles(Array.from(files));
        return;
    }

    // Fallback for some browsers: read from DataTransfer items
    if (dt.items && dt.items.length > 0) {
        const picked = [];
        for (let i = 0; i < dt.items.length; i++) {
            const item = dt.items[i];
            if (item.kind === 'file') {
                const file = item.getAsFile();
                if (file) picked.push(file);
            }
        }
        if (picked.length > 0) {
            handleFiles(picked);
        }
    }
}

function handleImageSelect(event) {
    const list = event.target && event.target.files ? Array.from(event.target.files) : [];
    if (list.length > 0) {
        handleFiles(list);
    }
    if (event.target) {
        event.target.value = '';
    }
}

function handleFile(file) {
    if (file) handleFiles([file]);
}

function renderMultiPreviewStrip() {
    const strip = document.getElementById('multiPreviewStrip');
    const badge = document.getElementById('multiImageCountBadge');
    const addMoreBtn = document.getElementById('addMoreImagesBtn');
    const previewImg = document.getElementById('previewImg');
    if (badge) {
        badge.textContent = `${selectedImageFiles.length} / 3 images`;
    }
    if (addMoreBtn) {
        addMoreBtn.disabled = selectedImageFiles.length >= 3;
    }
    if (previewImg && selectedImagePreviews.length > 0) {
        previewImg.src = selectedImagePreviews[0].src;
        previewImg.dataset.fileName = selectedImagePreviews[0].name;
    }
    if (!strip) return;
    if (selectedImagePreviews.length <= 1) {
        strip.innerHTML = '';
        return;
    }
    strip.innerHTML = selectedImagePreviews.map((item, idx) => `
        <div class="position-relative border rounded p-1 bg-white shadow-sm" style="width: 78px;">
            <img src="${item.src}" alt="${escapeHtml(item.name)}" class="rounded" style="width: 68px; height: 56px; object-fit: cover; cursor: pointer;" onclick="selectMainPreview(${idx})">
            <button type="button" class="btn btn-danger btn-sm position-absolute top-0 end-0 py-0 px-1" style="font-size: 0.68rem; line-height: 1.2;" onclick="removeSelectedImage(${idx})" aria-label="Remove image ${idx + 1}">&times;</button>
        </div>
    `).join('');
}

window.selectMainPreview = function (idx) {
    const previewImg = document.getElementById('previewImg');
    const item = selectedImagePreviews[idx];
    if (previewImg && item) {
        previewImg.src = item.src;
        previewImg.dataset.fileName = item.name;
    }
};

window.removeSelectedImage = function (idx) {
    selectedImageFiles.splice(idx, 1);
    selectedImagePreviews.splice(idx, 1);
    if (selectedImageFiles.length === 0) {
        resetUpload();
        return;
    }
    selectedImageFile = selectedImageFiles[0];
    selectedImageName = selectedImageFiles.map(f => f.name).join(', ');
    updateSelectedFileLabel(`${selectedImageFiles.length} image(s): ${selectedImageName}`);
    renderMultiPreviewStrip();
};

function handleFiles(fileList) {
    const valid = [];
    for (const file of fileList) {
        if (!file.type.startsWith('image/')) {
            showAlert('Please select valid image files only.', 'danger');
            continue;
        }
        if (file.size > 10 * 1024 * 1024) {
            showAlert('Each image size should be less than 10MB.', 'warning');
            continue;
        }
        valid.push(file);
    }
    if (!valid.length) return;

    const slotsLeft = Math.max(0, 3 - selectedImageFiles.length);
    if (slotsLeft === 0) {
        showAlert('Maximum 3 leaf photos allowed. Remove one to add another.', 'info');
        return;
    }
    const toAdd = valid.slice(0, slotsLeft);
    if (valid.length > slotsLeft) {
        showAlert('Using the first 3 selected leaf photos.', 'info');
    }

    toAdd.forEach((f) => selectedImageFiles.push(f));
    selectedImageFile = selectedImageFiles[0];
    selectedImageName = selectedImageFiles.map(f => f.name || 'leaf.jpg').join(', ');
    updateSelectedFileLabel(`${selectedImageFiles.length} / 3: ${selectedImageName}`);
    updatePredictReadiness(true, `${selectedImageFiles.length} leaf photo(s) ready`);

    toAdd.forEach((file) => {
        const reader = new FileReader();
        reader.onload = function (e) {
            selectedImagePreviews.push({ name: file.name || 'leaf.jpg', src: e.target.result });
            const previewImg = document.getElementById('previewImg');
            const imagePreview = document.getElementById('imagePreview');
            const uploadArea = document.getElementById('uploadArea');
            const cardBody = document.querySelector('.card-body');

            imagePreview.style.opacity = '1';
            imagePreview.style.transform = '';
            if (cardBody) {
                cardBody.style.opacity = '1';
                cardBody.style.transform = '';
            }
            if (selectedImagePreviews.length === 1 && previewImg) {
                previewImg.style.opacity = '0';
                previewImg.style.transform = 'scale(0.8)';
                previewImg.src = e.target.result;
                previewImg.dataset.fileName = file.name || 'leaf.jpg';
                if (previewRevealTimer !== null) clearTimeout(previewRevealTimer);
                previewRevealTimer = setTimeout(() => {
                    previewRevealTimer = null;
                    previewImg.style.transition = 'all 0.6s cubic-bezier(0.4, 0, 0.2, 1)';
                    previewImg.style.opacity = '1';
                    previewImg.style.transform = 'scale(1)';
                }, 100);
            }
            imagePreview.classList.remove('d-none');
            uploadArea.classList.add('d-none');
            imagePreview.classList.add('fade-in');
            renderMultiPreviewStrip();
        };
        reader.readAsDataURL(file);
    });
}

function updateSelectedFileLabel(fileName) {
    const fileLabel = document.getElementById('selectedFileLabel');
    if (!fileLabel) return;
    if (!fileName) {
        fileLabel.classList.add('d-none');
        fileLabel.innerHTML = '';
        return;
    }
    fileLabel.innerHTML = `<i class="fas fa-file-image"></i><span>${escapeHtml(fileName)}</span>`;
    fileLabel.classList.remove('d-none');
}

function displayImagePreview(file) {
    const reader = new FileReader();

    reader.onload = function (e) {
        const previewImg = document.getElementById('previewImg');
        const imagePreview = document.getElementById('imagePreview');
        const uploadArea = document.getElementById('uploadArea');
        const cardBody = document.querySelector('.card-body');

        // CRITICAL: Reset all opacity styles first to ensure full brightness
        imagePreview.style.opacity = '1';
        imagePreview.style.transform = '';
        if (cardBody) {
            cardBody.style.opacity = '1';
            cardBody.style.transform = '';
        }

        // Add loading animation
        previewImg.style.opacity = '0';
        previewImg.style.transform = 'scale(0.8)';

        previewImg.src = e.target.result;
        previewImg.dataset.fileName = selectedImageName;
        imagePreview.classList.remove('d-none');
        uploadArea.classList.add('d-none');

        // Smooth image reveal
        if (previewRevealTimer !== null) clearTimeout(previewRevealTimer);
        previewRevealTimer = setTimeout(() => {
            previewRevealTimer = null;
            previewImg.style.transition = 'all 0.6s cubic-bezier(0.4, 0, 0.2, 1)';
            previewImg.style.opacity = '1';
            previewImg.style.transform = 'scale(1)';
        }, 100);

        // Add fade-in animation
        imagePreview.classList.add('fade-in');

        // Add subtle hover effect
        previewImg.onmouseenter = function () {
            this.style.transform = 'scale(1.05) rotate(1deg)';
        };

        previewImg.onmouseleave = function () {
            this.style.transform = 'scale(1) rotate(0deg)';
        };
    };

    reader.readAsDataURL(file);
}

function resetUpload() {
    lastPredictionContext = null;
    lastPredictionResult = null;
    clearPendingUiTimers();
    stopSpeechSummary();
    const imagePreview = document.getElementById('imagePreview');
    const uploadArea = document.getElementById('uploadArea');
    const results = document.getElementById('results');
    const loading = document.getElementById('loading');
    const imageInput = document.getElementById('imageInput');
    const previewImg = document.getElementById('previewImg');
    const cardBody = document.querySelector('.card-body');
    const predictSection = document.getElementById('predict');

    // CRITICAL: Reset ALL opacity styles that could dim the page
    imagePreview.style.opacity = '';
    imagePreview.style.transform = '';
    imagePreview.style.transition = '';
    previewImg.style.opacity = '';
    previewImg.style.transform = '';
    previewImg.style.transition = '';
    if (cardBody) {
        cardBody.style.opacity = '';
        cardBody.style.transform = '';
    }

    // Reset all elements
    imagePreview.classList.add('d-none');
    uploadArea.classList.remove('d-none');
    results.classList.add('d-none');
    loading.classList.add('d-none');
    document.body.classList.remove('results-active');

    // Clear file input
    if (imageInput) imageInput.value = '';
    selectedImageFile = null;
    selectedImageFiles = [];
    selectedImagePreviews = [];
    selectedImageName = 'uploaded-image.jpg';
    lastAnalyzedImageSrc = '';
    lastAnalyzedImageName = '';
    updateSelectedFileLabel('');
    renderMultiPreviewStrip();
    setPredictBusy(false);
    updatePredictReadiness(false, 'Upload a leaf image to start analysis');

    // Reset image preview
    previewImg.src = '';

    // Remove fade-in class
    imagePreview.classList.remove('fade-in');

    // Make sure either upload area or webcam area is visible based on active tab
    const btnModeCamera = document.getElementById('btnModeCamera');
    const webcamArea = document.getElementById('webcamArea');
    if(btnModeCamera && btnModeCamera.classList.contains('btn-success')) {
        uploadArea.classList.add('d-none');
        webcamArea.classList.remove('d-none');
    }

    // Reset plant type input
    const plantType = document.getElementById('plantType');
    const knowPlantName = document.getElementById('knowPlantName');
    const plantNameInput = document.getElementById('plantNameInput');
    if (plantType) {
        plantType.value = '';
        plantType.style.opacity = '';
        plantType.style.transform = '';
    }
    // Keep plant choice for faster repeated uploads
    if (plantNameInput) {
        plantNameInput.style.opacity = '';
        plantNameInput.style.transform = '';
    }

    // Hide plant suggestions
    const plantSuggestions = document.getElementById('plantSuggestions');
    if (plantSuggestions) {
        plantSuggestions.classList.add('d-none');
        plantSuggestions.style.opacity = '';
        plantSuggestions.style.transform = '';
    }

    // Reset loading styles
    loading.style.opacity = '';
    loading.style.transform = '';
    loading.style.transition = '';

    // Reset results styles
    results.style.opacity = '';
    results.style.transform = '';
    results.style.transition = '';

    if (predictSection) {
        setTimeout(() => {
            predictSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 120);
    }
}

async function handlePrediction() {
    const imageInput = document.getElementById('imageInput');
    let filesToSend = selectedImageFiles.length > 0
        ? selectedImageFiles.slice(0, 3)
        : ((imageInput && imageInput.files && imageInput.files.length > 0) ? Array.from(imageInput.files).slice(0, 3) : (selectedImageFile ? [selectedImageFile] : []));
    const knowPlantName = document.getElementById('knowPlantName');
    const plantType = document.getElementById('plantType');

    // Final fallback: if a preview exists, reconstruct a File from preview data URL
    if (filesToSend.length === 0) {
        const previewImg = document.getElementById('previewImg');
        const imagePreview = document.getElementById('imagePreview');
        const previewVisible = imagePreview && !imagePreview.classList.contains('d-none');
        if (previewVisible && previewImg && previewImg.src && previewImg.src.startsWith('data:image/')) {
            try {
                const response = await fetch(previewImg.src);
                const blob = await response.blob();
                const filename = previewImg.dataset.fileName || selectedImageName || 'uploaded-image.jpg';
                const fallbackFile = new File([blob], filename, { type: blob.type || 'image/jpeg' });
                filesToSend = [fallbackFile];
                selectedImageFile = fallbackFile;
                selectedImageFiles = [fallbackFile];
            } catch (_err) {
                // keep empty; normal warning below will show
            }
        }
    }

    if (filesToSend.length === 0) {
        showAlert('Please select an image first.', 'warning');
        return;
    }

    const previewImg = document.getElementById('previewImg');
    if (previewImg && previewImg.src) {
        lastAnalyzedImageSrc = previewImg.src;
        lastAnalyzedImageName = filesToSend.length > 1
            ? `${filesToSend.length} leaf images (${filesToSend.map(f => f.name).join(', ')})`
            : (previewImg.dataset.fileName || filesToSend[0].name || 'leaf-image.jpg');
    }

    try {
        setPredictBusy(true);
        // Show loading state
        showLoading();
        const formData = new FormData();
        filesToSend.forEach(f => formData.append('images', f));
        formData.append('image', filesToSend[0]);
        const activeLang = window.CropI18n ? window.CropI18n.getCurrentLanguage() : 'en';
        formData.append('language', activeLang);

        // Add plant type only if user provided it
        if (knowPlantName.checked && plantType.value.trim()) {
            formData.append('plant_type', plantType.value.trim());
        }

        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 45000);

        const response = await fetch('/predict', {
            method: 'POST',
            body: formData,
            signal: controller.signal
        });
        clearTimeout(timeoutId);

        let result = {};
        try {
            result = await response.json();
        } catch (_jsonErr) {
            result = { error: 'Server returned an invalid response.' };
        }

        if (response.ok) {
            displayResults(result);
        } else if (result && result.code === 'NON_LEAF_IMAGE') {
            displayInvalidImageCard(result);
        } else {
            restorePreviewAfterError();
            showAlert(result.error || 'Prediction failed. Please try again.', 'danger');
        }
    } catch (error) {
        console.error('Error:', error);
        restorePreviewAfterError();
        if (error && error.name === 'AbortError') {
            showAlert('Prediction took too long. Please try a smaller/clearer image or try again.', 'warning');
        } else {
            showAlert('Network error. Please check your connection and try again.', 'danger');
        }
    } finally {
        hideLoading();
        setPredictBusy(false);
    }
}

function showLoading() {
    clearPendingUiTimers();
    const loading = document.getElementById('loading');
    const imagePreview = document.getElementById('imagePreview');
    const results = document.getElementById('results');
    const cardBody = document.querySelector('.card-body');
    const loadingSkeleton = document.getElementById('loadingSkeleton');

    // Ensure card body stays at full opacity (don't dim it)
    if (cardBody) {
        cardBody.style.opacity = '1';
    }

    // Hide results first
    results.classList.add('d-none');
    results.style.opacity = '';
    results.style.transform = '';

    // Smooth transition out - hide preview without dimming the page
    imagePreview.style.transition = 'all 0.3s ease';
    imagePreview.style.opacity = '0';
    imagePreview.style.transform = 'scale(0.98)';

    loadingShowTimer = setTimeout(() => {
        loadingShowTimer = null;
        imagePreview.classList.add('d-none');
        // Clear opacity after hiding to prevent it affecting other elements
        imagePreview.style.opacity = '';
        imagePreview.style.transform = '';

        loading.classList.remove('d-none');
        if (loadingSkeleton) loadingSkeleton.classList.remove('d-none');

        // Add loading animation
        loading.style.opacity = '0';
        loading.style.transform = 'translateY(20px)';

        loadingRevealTimer = setTimeout(() => {
            loadingRevealTimer = null;
            loading.style.transition = 'all 0.6s cubic-bezier(0.4, 0, 0.2, 1)';
            loading.style.opacity = '1';
            loading.style.transform = 'translateY(0)';
        }, 100);
    }, 200);
}

function hideLoading() {
    if (loadingShowTimer !== null) {
        clearTimeout(loadingShowTimer);
        loadingShowTimer = null;
    }
    if (loadingRevealTimer !== null) {
        clearTimeout(loadingRevealTimer);
        loadingRevealTimer = null;
    }
    const loading = document.getElementById('loading');
    const loadingSkeleton = document.getElementById('loadingSkeleton');
    loading.classList.add('d-none');
    loading.style.opacity = '';
    loading.style.transform = '';
    if (loadingSkeleton) loadingSkeleton.classList.add('d-none');
}

function displayResults(result) {
    lastPredictionResult = result;
    lastPredictionContext = {
        predicted_class: result.prediction || null,
        confidence: result.confidence || 0,
        is_uncertain: Boolean(result.is_uncertain),
        top3_predictions: Array.isArray(result.top3_predictions) ? result.top3_predictions : [],
        health_indicators: result.real_time_analysis?.health_indicators || {}
    };

    clearPendingUiTimers();
    const resultsDiv = document.getElementById('results');
    const predictionResult = document.getElementById('predictionResult');
    const loading = document.getElementById('loading');
    const imagePreview = document.getElementById('imagePreview');
    const cardBody = document.querySelector('.card-body');

    // Ensure card body is at full opacity
    if (cardBody) {
        cardBody.style.opacity = '1';
        cardBody.style.transform = '';
    }
    if (imagePreview) {
        imagePreview.classList.add('d-none');
        imagePreview.style.opacity = '';
        imagePreview.style.transform = '';
    }

    // Smooth transition from loading
    loading.style.transition = 'all 0.4s ease';
    loading.style.opacity = '0';
    loading.style.transform = 'translateY(-20px)';

    resultsShowTimer = setTimeout(() => {
        resultsShowTimer = null;
        loading.classList.add('d-none');
        loading.style.opacity = '';
        loading.style.transform = '';

        // Create results HTML
        const resultsHTML = createResultsHTML(result);
        predictionResult.innerHTML = resultsHTML;
        document.body.classList.add('results-active');

        // If the response didn't include enriched fields, fetch full details and re-render.
        try {
            const needsEnrichment = !result.disease_info
                || !result.disease_info.spread
                || !Array.isArray(result.disease_info.favorable_conditions)
                || !Array.isArray(result.disease_info.quick_actions)
                || !result.disease_info.problem_type
                || !result.disease_info.severity;

            if (needsEnrichment && result.prediction) {
                const activeLang = window.CropI18n ? window.CropI18n.getCurrentLanguage() : 'en';
                fetch(`/api/disease/${encodeURIComponent(result.prediction)}?language=${encodeURIComponent(activeLang)}`)
                    .then(r => r.ok ? r.json() : null)
                    .then(data => {
                        if (data && !data.error) {
                            const patched = { ...result, disease_info: data };
                            lastPredictionResult = patched;
                            predictionResult.innerHTML = createResultsHTML(patched);
                            revealProgressiveSections(predictionResult);
                        }
                    })
                    .catch(() => { /* ignore */ });
            }
        } catch (_e) {
            // ignore
        }

        // Show results with animation
        resultsDiv.classList.remove('d-none');
        resultsDiv.style.opacity = '0';
        resultsDiv.style.transform = 'translateY(30px) scale(0.95)';

        resultsRevealTimer = setTimeout(() => {
            resultsRevealTimer = null;
            resultsDiv.style.transition = 'all 0.8s cubic-bezier(0.4, 0, 0.2, 1)';
            resultsDiv.style.opacity = '1';
            resultsDiv.style.transform = 'translateY(0) scale(1)';
            resultsDiv.classList.add('fade-in');
            revealProgressiveSections(predictionResult);
        }, 100);

        // Animate confidence bar
        setTimeout(() => {
            const confidenceFill = document.querySelector('.confidence-fill');
            if (confidenceFill) {
                const confidence = result.confidence || 0;
                confidenceFill.style.width = `${confidence * 100}%`;
            }
        }, 600);

        // Scroll to results smoothly and move focus to results heading for screen readers
        setTimeout(() => {
            resultsDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
            const resultsHeading = document.getElementById('resultsHeading');
            if (resultsHeading) {
                resultsHeading.focus({ preventScroll: true });
            }
        }, 300);

    }, 200);
}

function displayInvalidImageCard(result) {
    lastPredictionContext = null;
    clearPendingUiTimers();
    const resultsDiv = document.getElementById('results');
    const predictionResult = document.getElementById('predictionResult');
    const loading = document.getElementById('loading');
    const imagePreview = document.getElementById('imagePreview');

    loading.classList.add('d-none');
    loading.style.opacity = '';
    loading.style.transform = '';
    if (imagePreview) {
        imagePreview.classList.add('d-none');
        imagePreview.style.opacity = '';
        imagePreview.style.transform = '';
    }
    document.body.classList.add('results-active');

    const debugBits = [];
    if (typeof result.leaf_score === 'number') debugBits.push(`${uiT('lbl_leaf_score', 'Leaf score:')} ${result.leaf_score}`);
    if (typeof result.green_ratio === 'number') debugBits.push(`${uiT('lbl_green_coverage', 'Green coverage:')} ${(result.green_ratio * 100).toFixed(1)}%`);
    if (typeof result.face_count === 'number') debugBits.push(`${uiT('lbl_faces', 'Faces:')} ${result.face_count}`);

    const reasonsList = Array.isArray(result.reasons) && result.reasons.length
        ? `<ul class="mb-2 mt-1">${result.reasons.map(r => `<li><strong>${escapeHtml(r)}</strong></li>`).join('')}</ul>`
        : '';

    predictionResult.innerHTML = `
        <div class="invalid-image-card progressive-section is-visible">
            <h5 class="invalid-image-title">
                <i class="fas fa-ban me-2"></i>${escapeHtml(uiT('lbl_invalid_leaf_title', 'Image Rejected — Not a Valid Leaf'))}
            </h5>
            <p class="mb-2">${escapeHtml(result.error || 'Please upload a clear leaf image for disease analysis.')}</p>
            ${reasonsList}
            ${debugBits.length ? `<p class="invalid-image-metrics">${escapeHtml(debugBits.join(' | '))}</p>` : ''}
            <div class="invalid-image-guide mt-3">
                <div class="fw-bold mb-1">${escapeHtml(uiT('lbl_quality_checklist', 'Use this quality checklist:'))}</div>
                <ul class="mb-0">
                    <li>${escapeHtml(uiT('chk_1', 'Take a close photo of one leaf that fills most of the frame.'))}</li>
                    <li>${escapeHtml(uiT('chk_2', 'Use bright light; avoid blur, glare, or shadows.'))}</li>
                    <li>${escapeHtml(uiT('chk_3', 'Avoid people, posters, text, and cluttered backgrounds.'))}</li>
                    <li>${escapeHtml(uiT('chk_4', 'Upload 2-3 angles if symptoms are unclear.'))}</li>
                </ul>
            </div>
            <div class="text-center mt-3">
                <button class="btn btn-success" onclick="resetUpload()">
                    <i class="fas fa-plus me-2"></i>${escapeHtml(uiT('btn_analyze_another', 'Analyze Another Image'))}
                </button>
            </div>
        </div>
    `;

    resultsDiv.classList.remove('d-none');
    resultsDiv.style.opacity = '1';
    resultsDiv.style.transform = 'none';
    resultsDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
    const resultsHeading = document.getElementById('resultsHeading');
    if (resultsHeading) {
        resultsHeading.focus({ preventScroll: true });
    }
}

function createResultsHTML(result) {
    const {
        prediction,
        confidence,
        is_healthy,
        disease_info,
        image_quality,
        leaf_health_summary,
        plant_validation,
        plant_type_warning,
        suggested_plant_type,
        original_plant_type,
        image_saved,
        top3_predictions,
        top3_disease_info,
        differential_note,
        tta_applied,
        images_analyzed,
        ai_help,
        ai_unknown_diagnosis,
        cnn_prediction,
        cnn_confidence,
        is_uncertain
    } = result;

    // Format prediction name (prefer localized disease_info.name when available)
    const safePrediction = String(prediction || 'Unknown');
    const rawDisplayTitle = (disease_info && disease_info.name)
        ? String(disease_info.name)
        : safePrediction.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    const predictionName = escapeHtml(rawDisplayTitle);

    // Calculate confidence percentage
    const confidencePercent = Math.round((confidence || 0) * 100);
    const confidenceTier = confidencePercent >= 80 ? 'high' : (confidencePercent >= 55 ? 'medium' : 'low');
    const confidenceBadgeClass = confidenceTier === 'high' ? 'good' : 'warn';
    const confidenceLabel = confidenceTier === 'high'
        ? uiT('lbl_high_conf', 'High confidence')
        : (confidenceTier === 'medium' ? uiT('lbl_med_conf', 'Medium confidence') : uiT('lbl_low_conf', 'Low / review'));
    const confidenceMeaning = confidenceTier === 'high'
        ? uiT('msg_high_conf', 'Prediction is likely reliable. Still verify severe cases in field.')
        : confidenceTier === 'medium'
            ? uiT('msg_med_conf', 'Useful signal, but cross-check symptoms and upload one more photo.')
            : uiT('msg_low_conf', 'Model is uncertain. Treat this as review-needed before action.');
    const inferenceMethod = result.method ? String(result.method).replace(/_/g, ' ') : 'model inference';
    const qualityIssues = Array.isArray(image_quality?.issues) ? image_quality.issues : [];
    const qualityLabel = qualityIssues.length === 0
        ? uiT('lbl_good_quality', 'Good image quality')
        : (qualityIssues.length <= 2 ? uiT('lbl_fair_quality', 'Fair image quality') : uiT('lbl_poor_quality', 'Poor image quality'));
    const uncertainMode = Boolean(is_uncertain) || String(prediction || '').toLowerCase().startsWith('unknown');

    // Prepare top-3 predictions with bars and causal type
    let top3HTML = '';
    const top3Source = Array.isArray(top3_disease_info) && top3_disease_info.length > 0
        ? top3_disease_info
        : (Array.isArray(top3_predictions) ? top3_predictions : []);
    if (top3Source.length > 0) {
        top3HTML = `
            <div class="mt-3">
                <h4 class="h6">${escapeHtml(uiT('lbl_top3', 'Top-3 Differential Candidates'))}</h4>
                <div class="top3-list" role="list" aria-label="${escapeHtml(uiT('lbl_top3', 'Top 3 predicted diseases'))}">
                    ${top3Source.map((p, idx) => {
            const rawName = (p.disease_info && p.disease_info.name)
                ? p.disease_info.name
                : (p.display_name || (p.class || '').replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()));
            const pType = (p.disease_info && p.disease_info.problem_type) ? p.disease_info.problem_type : '';
            const pct = Math.round((p.confidence || 0) * 100);
            return `
                <div class="top3-row" role="listitem">
                    <div class="top3-row-header">
                        <span><strong>${idx + 1}.</strong> ${escapeHtml(rawName)}${pType ? ` <small class="text-body-secondary">(${escapeHtml(pType)})</small>` : ''}</span>
                        <span>${pct}%</span>
                    </div>
                    <div class="top3-bar" aria-hidden="true">
                        <div class="top3-bar-fill" style="width: ${pct}%"></div>
                    </div>
                </div>
            `;
        }).join('')}
                </div>
                ${differential_note ? `
                    <div class="differential-box" role="note">
                        <strong><i class="fas fa-balance-scale me-1" aria-hidden="true"></i>${escapeHtml(uiT('lbl_lookalike', 'Look-alike comparison:'))}</strong>
                        ${escapeHtml(differential_note.message)}
                        ${differential_note.clue ? `<div class="mt-1">${escapeHtml(differential_note.clue)}</div>` : ''}
                    </div>
                ` : ''}
            </div>
        `;
    }

    // Uncertainty notice
    const uncertaintyHTML = is_uncertain
        ? `<p class="text-warning small mb-2">${escapeHtml(uiT('lbl_uncertainty_note', 'Note: Model is uncertain. This may be unknown/out-of-distribution.'))}</p>`
        : '';

    // Determine status class
    const statusClass = is_healthy ? 'status-healthy' : 'status-diseased';
    const statusText = is_healthy ? uiT('lbl_status_healthy', 'Healthy') : uiT('lbl_status_diseased', 'Diseased');

    // Create plant validation warnings
    let plantValidationHTML = '';
    if (plant_validation) {
        const validationClass = plant_validation.is_correct ? 'alert-success' : 'alert-warning';
        plantValidationHTML = `
            <div class="alert ${validationClass} alert-dismissible fade show mb-3">
                <i class="fas fa-${plant_validation.is_correct ? 'check-circle' : 'exclamation-triangle'} me-2"></i>
                <strong>${escapeHtml(uiT('lbl_plant_validation', 'Plant Type Validation:'))}</strong> ${escapeHtml(plant_validation.message)}
                ${plant_validation.suggested_plant ? `<br><small>${escapeHtml(uiT('lbl_suggested', 'Suggested:'))} <strong>${escapeHtml(plant_validation.suggested_plant)}</strong></small>` : ''}
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
            </div>
        `;
    }

    if (plant_type_warning) {
        plantValidationHTML += `
            <div class="alert alert-warning alert-dismissible fade show mb-3">
                <i class="fas fa-exclamation-triangle me-2"></i>
                <strong>${escapeHtml(uiT('lbl_plant_warning', 'Plant Type Warning:'))}</strong> ${escapeHtml(plant_type_warning)}
                ${suggested_plant_type ? `<br><small>${escapeHtml(uiT('lbl_suggested_plant', 'Suggested plant type:'))} <strong>${escapeHtml(suggested_plant_type)}</strong></small>` : ''}
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
            </div>
        `;
    }

    const notAvailText = uiT('lbl_not_available', 'Not available');
    // Get disease information with fallback
    const diseaseData = disease_info || {
        name: rawDisplayTitle,
        description: notAvailText,
        symptoms: [notAvailText],
        treatment: [notAvailText],
        prevention: [notAvailText]
    };

    const toListHTML = (items, emptyText = notAvailText) => {
        if (!Array.isArray(items) || items.length === 0) {
            return `<li class="text-muted">${escapeHtml(emptyText)}</li>`;
        }
        return items.map(i => `<li>${escapeHtml(i)}</li>`).join('');
    };

    const collapsibleListHTML = (items, itemClass, listId, initial = 4) => {
        if (!Array.isArray(items) || items.length === 0) {
            return `<div class="${itemClass} text-muted">${escapeHtml(notAvailText)}</div>`;
        }
        const safeInitial = Math.max(1, initial);
        const visible = items.slice(0, safeInitial);
        const hidden = items.slice(safeInitial);
        return `
            ${visible.map(item => `<div class="${itemClass}">${escapeHtml(item)}</div>`).join('')}
            ${hidden.length > 0 ? `
                <div class="collapse" id="${listId}">
                    ${hidden.map(item => `<div class="${itemClass}">${escapeHtml(item)}</div>`).join('')}
                </div>
                <button class="btn btn-sm btn-link px-0 show-more-btn" type="button" data-bs-toggle="collapse" data-bs-target="#${listId}" aria-expanded="false" aria-controls="${listId}">
                    ${escapeHtml(uiT('btn_show_more', 'Show more'))}
                </button>
            ` : ''}
        `;
    };

    const labDetailsGridHTML = `
        <div class="row g-3 mt-2">
            <div class="col-lg-4">
                <div class="details-summary-card">
                    <div class="details-summary-title">${escapeHtml(uiT('lbl_quick_summary', 'Quick summary'))}</div>
                    <div class="details-pills">
                        <div class="details-pill">
                            <div class="details-pill-label">${escapeHtml(uiT('lbl_crop', 'Crop'))}</div>
                            <div class="details-pill-value">${escapeHtml(diseaseData.crop_type || notAvailText)}</div>
                        </div>
                        <div class="details-pill">
                            <div class="details-pill-label">${escapeHtml(uiT('lbl_causal_agent', 'Causal agent'))}</div>
                            <div class="details-pill-value">${escapeHtml(diseaseData.causal_agent || diseaseData.problem_type || notAvailText)}</div>
                        </div>
                        <div class="details-pill">
                            <div class="details-pill-label">${escapeHtml(uiT('lbl_problem_type', 'Problem type'))}</div>
                            <div class="details-pill-value">${escapeHtml(diseaseData.problem_type || notAvailText)}</div>
                        </div>
                        <div class="details-pill">
                            <div class="details-pill-label">${escapeHtml(uiT('lbl_severity', 'Severity'))}</div>
                            <div class="details-pill-value">${escapeHtml(diseaseData.severity || notAvailText)}</div>
                        </div>
                        <div class="details-pill">
                            <div class="details-pill-label">${escapeHtml(uiT('lbl_action_urgency', 'Action urgency'))}</div>
                            <div class="details-pill-value">${escapeHtml(diseaseData.urgency || notAvailText)}</div>
                        </div>
                        <div class="details-pill">
                            <div class="details-pill-label">${escapeHtml(uiT('lbl_affected_parts', 'Affected parts'))}</div>
                            <div class="details-pill-value">${escapeHtml(Array.isArray(diseaseData.affected_parts) ? diseaseData.affected_parts.join(', ') : notAvailText)}</div>
                        </div>
                    </div>
                </div>
            </div>

            <div class="col-lg-8">
                <div class="details-section mb-3">
                    <div class="details-section-title"><i class="fas fa-search me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_diag_clues', 'Key visual diagnostic clues'))}</div>
                    <p class="details-section-text">${escapeHtml(diseaseData.differential_clues || notAvailText)}</p>
                </div>

                <div class="details-section mb-3">
                    <div class="details-section-title"><i class="fas fa-share-alt me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_spread', 'How it can spread'))}</div>
                    <p class="details-section-text">${escapeHtml(diseaseData.spread || notAvailText)}</p>
                </div>

                <div class="details-section">
                    <div class="details-section-title"><i class="fas fa-cloud-sun-rain me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_favorable', 'Favorable conditions'))}</div>
                    <ul class="details-list">
                        ${toListHTML(diseaseData.favorable_conditions)}
                    </ul>
                </div>
            </div>
        </div>
    `;

    const careActionGridHTML = `
        <div class="row g-3 mt-2">
            <div class="col-lg-6">
                <div class="details-section">
                    <div class="details-section-title"><i class="fas fa-seedling me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_organic', 'Cultural & organic steps'))}</div>
                    <ul class="details-list">
                        ${toListHTML(diseaseData.organic_management || diseaseData.quick_actions)}
                    </ul>
                </div>
            </div>

            <div class="col-lg-6">
                <div class="details-section">
                    <div class="details-section-title"><i class="fas fa-flask me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_treatment', 'Targeted control'))}</div>
                    <ul class="details-list">
                        ${toListHTML(diseaseData.targeted_control || diseaseData.treatment)}
                    </ul>
                </div>
            </div>

            <div class="col-lg-6">
                <div class="details-section">
                    <div class="details-section-title"><i class="fas fa-bolt me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_quick_actions', 'Quick actions (what to do now)'))}</div>
                    <ul class="details-list">
                        ${toListHTML(diseaseData.quick_actions)}
                    </ul>
                </div>
            </div>

            <div class="col-lg-6">
                <div class="details-section">
                    <div class="details-section-title"><i class="fas fa-user-md me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_when_help', 'When to seek expert help'))}</div>
                    <ul class="details-list">
                        ${toListHTML(diseaseData.when_to_seek_help)}
                    </ul>
                </div>
            </div>

            <div class="col-12">
                <div class="details-section details-section-danger">
                    <div class="details-section-title"><i class="fas fa-ban me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_do_not', 'What NOT to do'))}</div>
                    <ul class="details-list">
                        ${toListHTML(diseaseData.do_not)}
                    </ul>
                    ${diseaseData.note ? `<div class="details-note"><i class="fas fa-info-circle me-1" aria-hidden="true"></i>${escapeHtml(diseaseData.note)}</div>` : ''}
                </div>
            </div>
        </div>
    `;

    let qualityHTML = '';
    if (image_quality && image_quality.metrics) {
        const issues = Array.isArray(image_quality.issues) ? image_quality.issues : [];
        if (issues.length > 0) {
            qualityHTML = `
                <div class="alert alert-warning mt-2 mb-2">
                    <strong>${escapeHtml(uiT('lbl_quality_warning', 'Image quality warning:'))}</strong> ${escapeHtml(issues.join(', '))}.
                    ${escapeHtml(uiT('msg_better_lighting', 'Better lighting/focus can improve accuracy.'))}
                </div>
            `;
        }
    }

    const feedbackBar = `
        <div class="feedback-card mt-4" id="feedbackBar" data-prediction="${escapeHtml(safePrediction)}" data-display-name="${escapeHtml(rawDisplayTitle)}" data-confidence="${confidence || 0}" data-images="${Number(images_analyzed) || 1}">
            <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-2">
                <div class="feedback-card-title">
                    <i class="fas fa-clipboard-check text-success me-2" aria-hidden="true"></i>
                    <span>${escapeHtml(uiT('lbl_feedback_prompt', 'Was this diagnosis accurate?'))}</span>
                </div>
                <button type="button" class="btn btn-sm btn-link text-success fw-semibold p-0 text-decoration-none open-feedback-log-btn admin-feedback-inline-link ${currentUser && currentUser.is_admin ? '' : 'd-none'}">
                    <i class="fas fa-shield-halved me-1" aria-hidden="true"></i>View Feedback Log &rarr;
                </button>
            </div>
            <div class="feedback-btn-row d-flex flex-wrap align-items-center gap-2">
                <button type="button" class="btn btn-sm btn-fb-choice btn-fb-yes feedback-btn" data-correct="true" data-prediction="${escapeHtml(safePrediction)}" data-confidence="${confidence || 0}">
                    <i class="fas fa-thumbs-up me-1" aria-hidden="true"></i>${escapeHtml(uiT('btn_yes', 'Yes, Accurate'))}
                </button>
                <button type="button" class="btn btn-sm btn-fb-choice btn-fb-no feedback-btn" data-correct="false" data-prediction="${escapeHtml(safePrediction)}" data-confidence="${confidence || 0}">
                    <i class="fas fa-thumbs-down me-1" aria-hidden="true"></i>${escapeHtml(uiT('btn_no', 'No, Wrong'))}
                </button>
                <span id="feedbackSavedStatus" class="feedback-saved-pill d-none" role="status" aria-live="polite"></span>
            </div>
            <div id="feedbackCorrectionTray" class="feedback-correction-tray d-none mt-3">
                <div class="row g-2">
                    <div class="col-sm-6">
                        <label for="feedbackExpectedInput" class="form-label small fw-semibold mb-1">Actual disease or crop (optional)</label>
                        <input type="text" id="feedbackExpectedInput" class="form-control form-control-sm" placeholder="e.g., Healthy Corn, Rice Brown Spot...">
                    </div>
                    <div class="col-sm-6">
                        <label for="feedbackNotesInput" class="form-label small fw-semibold mb-1">Quick note (optional)</label>
                        <input type="text" id="feedbackNotesInput" class="form-control form-control-sm" placeholder="e.g., Blurry photo or mixed spots...">
                    </div>
                </div>
                <div class="d-flex gap-2 mt-2">
                    <button type="button" id="submitCorrectionBtn" class="btn btn-sm btn-danger">
                        <i class="fas fa-check me-1" aria-hidden="true"></i>Save Correction
                    </button>
                    <button type="button" id="cancelCorrectionBtn" class="btn btn-sm btn-outline-secondary">Cancel</button>
                </div>
            </div>
        </div>
    `;

    const telemetryHTML = leaf_health_summary ? `
        <div class="mt-3">
            <h4 class="h6">${escapeHtml(uiT('lbl_telemetry', 'Visual Leaf & Image Telemetry'))}</h4>
            <div class="telemetry-grid">
                <div class="telemetry-card">
                    <div class="telemetry-label">${escapeHtml(uiT('lbl_green_foliage', 'Green Foliage'))}</div>
                    <div class="telemetry-value">${escapeHtml(leaf_health_summary.green_foliage_percent)}%</div>
                </div>
                <div class="telemetry-card">
                    <div class="telemetry-label">${escapeHtml(uiT('lbl_visual_stress', 'Visual Stress'))}</div>
                    <div class="telemetry-value">${escapeHtml(leaf_health_summary.stress_signal)}</div>
                </div>
                <div class="telemetry-card">
                    <div class="telemetry-label">${escapeHtml(uiT('lbl_sharpness', 'Sharpness'))}</div>
                    <div class="telemetry-value">${escapeHtml(leaf_health_summary.sharpness)}</div>
                </div>
                <div class="telemetry-card">
                    <div class="telemetry-label">${escapeHtml(uiT('lbl_lighting', 'Lighting'))}</div>
                    <div class="telemetry-value">${escapeHtml(leaf_health_summary.lighting)} (${escapeHtml(leaf_health_summary.resolution)})</div>
                </div>
            </div>
        </div>
    ` : '';

    const aiHelpHTML = (uncertainMode && (ai_help || ai_unknown_diagnosis)) ? `
        <div class="progressive-section ai-help-panel" role="region" aria-label="${escapeHtml(uiT('lbl_followup_steps', 'Uncertainty guidance'))}">
            <h4 class="h6 fw-bold mb-2"><i class="fas fa-compass me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_followup_steps', 'Recommended Follow-Up Steps'))}</h4>
            ${ai_unknown_diagnosis && Array.isArray(ai_unknown_diagnosis.suspected_stress_pattern) ? `
                <p class="small mb-2"><strong>${escapeHtml(uiT('lbl_observed_pattern', 'Observed visual pattern:'))}</strong> ${escapeHtml(ai_unknown_diagnosis.suspected_stress_pattern.join(', ').replace(/_/g, ' '))}</p>
            ` : ''}
            ${ai_help && Array.isArray(ai_help.quality_advice) && ai_help.quality_advice.length ? `
                <ul class="mb-2">${ai_help.quality_advice.map(a => `<li>${escapeHtml(a)}</li>`).join('')}</ul>
            ` : ''}
            ${ai_help && Array.isArray(ai_help.follow_up_steps) ? `
                <ul class="mb-0">${ai_help.follow_up_steps.map(s => `<li>${escapeHtml(s)}</li>`).join('')}</ul>
            ` : ''}
        </div>
    ` : '';

    const speechSummary = [
        `${uiT('lbl_diagnosis_spoken', 'Diagnosis:')} ${rawDisplayTitle}.`,
        `${uiT('lbl_status', 'Status:')} ${statusText}. ${uiT('lbl_confidence', 'Confidence')}: ${confidencePercent} ${uiT('lbl_percent', 'percent')}.`,
        diseaseData.causal_agent ? `${uiT('lbl_causal_agent', 'Causal agent')}: ${diseaseData.causal_agent}.` : '',
        diseaseData.urgency ? `${uiT('lbl_urgency', 'Urgency')}: ${diseaseData.urgency}.` : '',
        diseaseData.description || '',
        Array.isArray(diseaseData.quick_actions) && diseaseData.quick_actions.length
            ? `${uiT('lbl_quick_action_spoken', 'Quick action:')} ${diseaseData.quick_actions[0]}`
            : ''
    ].filter(Boolean).join(' ');

    const overviewHTML = `
        ${plantValidationHTML}
        ${qualityHTML}
        <div class="row">
            <div class="col-lg-5 mb-3 mb-lg-0">
                <h4 class="h6 mb-3">${escapeHtml(uiT('lbl_uploaded_image', 'Uploaded Image:'))}</h4>
                <div class="uploaded-image-panel">
                    ${lastAnalyzedImageSrc ? `
                        <img src="${lastAnalyzedImageSrc}" alt="${escapeHtml(lastAnalyzedImageName || 'leaf image')}" class="uploaded-analysis-image">
                        <div class="uploaded-image-meta">
                            <i class="fas fa-image me-1" aria-hidden="true"></i>${escapeHtml(lastAnalyzedImageName || '')}
                        </div>
                    ` : `
                        <div class="uploaded-image-placeholder">
                            <i class="fas fa-image fa-2x mb-2" aria-hidden="true"></i>
                            <div>${escapeHtml(uiT('lbl_no_img_preview', 'No image preview available'))}</div>
                        </div>
                    `}
                </div>
            </div>
            <div class="col-lg-7">
                <div class="d-flex justify-content-between align-items-center mb-3 flex-wrap gap-2">
                    <h4 class="h6 mb-0">${escapeHtml(uiT('lbl_prediction_summary', 'Prediction Summary:'))}</h4>
                    <div class="d-flex flex-wrap gap-2">
                        <button type="button" id="askAgriBotBtn" class="btn btn-sm btn-success" data-disease="${escapeHtml(safePrediction)}" data-display-name="${escapeHtml(rawDisplayTitle)}">
                            <i class="fas fa-comments me-1" aria-hidden="true"></i>${escapeHtml(uiT('btn_ask_bot', 'Ask AgriBot'))}
                        </button>
                        <button type="button" id="readAloudBtn" class="btn btn-sm btn-outline-primary read-aloud-btn" data-speaking="false" data-summary="${escapeHtml(speechSummary)}" aria-pressed="false">
                            <i class="fas fa-volume-up me-1" aria-hidden="true"></i>${escapeHtml(uiT('btn_read_aloud', 'Read Aloud'))}
                        </button>
                    </div>
                </div>
                <div class="disease-info">
                    <div class="result-badges">
                        <span class="result-badge ${confidenceBadgeClass}">${escapeHtml(confidenceLabel)}</span>
                        <span class="result-badge">${escapeHtml(uiT('lbl_method', 'Method:'))} ${escapeHtml(inferenceMethod)}</span>
                        ${tta_applied ? `<span class="result-badge good">${escapeHtml(uiT('lbl_multi_view_tta', 'Multi-view TTA'))}</span>` : ''}
                        ${Number(images_analyzed) > 1 ? `<span class="result-badge good">${escapeHtml(uiT('lbl_images_fused', '{n} leaf photos fused').replace('{n}', images_analyzed))}</span>` : ''}
                        ${diseaseData.urgency ? `<span class="result-badge">${escapeHtml(uiT('lbl_urgency', 'Urgency'))}: ${escapeHtml(diseaseData.urgency)}</span>` : ''}
                    </div>
                    <h4 class="h5 ${statusClass}">${predictionName}</h4>
                    ${diseaseData.causal_agent ? `<p class="mb-1 small"><strong>${escapeHtml(uiT('lbl_causal_agent', 'Causal Agent'))}:</strong> ${escapeHtml(diseaseData.causal_agent)}</p>` : ''}
                    <p class="mb-2"><strong>${escapeHtml(uiT('lbl_status', 'Status:'))}</strong> <span class="${statusClass}">${escapeHtml(statusText)}</span> &bull; <strong>${escapeHtml(uiT('lbl_severity', 'Severity:'))}</strong> ${escapeHtml(diseaseData.severity || notAvailText)}</p>
                    <p class="mb-2"><strong>${escapeHtml(uiT('lbl_confidence', 'Confidence'))}:</strong> ${confidencePercent}%</p>
                    ${uncertaintyHTML}
                    <div class="confidence-bar" role="progressbar" aria-label="${escapeHtml(uiT('lbl_confidence', 'Prediction confidence'))}" aria-valuenow="${confidencePercent}" aria-valuemin="0" aria-valuemax="100">
                        <div class="confidence-fill" style="width: ${confidencePercent}%"></div>
                    </div>
                    ${top3HTML}
                </div>
                <h4 class="h6 mt-3 mb-2">${escapeHtml(uiT('lbl_description', 'Description:'))}</h4>
                <p class="text-body-secondary">${escapeHtml(diseaseData.description)}</p>
            </div>
        </div>
    `;

    const quickAction = Array.isArray(diseaseData.quick_actions) && diseaseData.quick_actions.length > 0
        ? diseaseData.quick_actions[0]
        : notAvailText;

    const careGuideHTML = `
        <div class="mt-1 care-guide-shell" id="careSection">
            <div class="quick-action-strip">
                <strong><i class="fas fa-bolt me-1"></i>${escapeHtml(uiT('lbl_quick_action', 'Quick action first:'))}</strong> ${escapeHtml(quickAction)}
            </div>
            <ul class="nav nav-pills mb-3 sticky-result-tabs care-tabs" id="careTabs" role="tablist">
                <li class="nav-item" role="presentation">
                    <button class="nav-link active" id="symptoms-tab" data-bs-toggle="tab" data-bs-target="#symptoms-pane" type="button" role="tab" aria-controls="symptoms-pane" aria-selected="true">
                        <i class="fas fa-triangle-exclamation me-1"></i>${escapeHtml(uiT('lbl_symptoms', 'Symptoms'))}
                    </button>
                </li>
                <li class="nav-item" role="presentation">
                    <button class="nav-link" id="treatment-tab" data-bs-toggle="tab" data-bs-target="#treatment-pane" type="button" role="tab" aria-controls="treatment-pane" aria-selected="false">
                        <i class="fas fa-syringe me-1"></i>${escapeHtml(uiT('lbl_treatment', 'Treatment'))}
                    </button>
                </li>
                <li class="nav-item" role="presentation">
                    <button class="nav-link" id="prevention-tab" data-bs-toggle="tab" data-bs-target="#prevention-pane" type="button" role="tab" aria-controls="prevention-pane" aria-selected="false">
                        <i class="fas fa-shield-virus me-1"></i>${escapeHtml(uiT('lbl_prevention', 'Prevention'))}
                    </button>
                </li>
            </ul>
            <div class="tab-content care-tab-content">
                <div class="tab-pane fade show active" id="symptoms-pane" role="tabpanel" aria-labelledby="symptoms-tab" tabindex="0">
                    <div class="symptoms-list">
                        ${collapsibleListHTML(diseaseData.symptoms, 'symptom-item', 'symptomsMore', 4)}
                    </div>
                </div>
                <div class="tab-pane fade" id="treatment-pane" role="tabpanel" aria-labelledby="treatment-tab" tabindex="0">
                    <div class="treatment-list">
                        ${collapsibleListHTML(diseaseData.treatment, 'treatment-item', 'treatmentMore', 4)}
                    </div>
                </div>
                <div class="tab-pane fade" id="prevention-pane" role="tabpanel" aria-labelledby="prevention-tab" tabindex="0">
                    <div class="prevention-list">
                        ${collapsibleListHTML(diseaseData.prevention, 'prevention-item', 'preventionMore', 4)}
                    </div>
                </div>
            </div>
        </div>
    `;

    const nextStepsHTML = `
        ${image_saved && image_saved.saved ? `
            <div class="alert ${image_saved.is_duplicate ? 'alert-info' : 'alert-success'} alert-dismissible fade show mt-3">
                <i class="fas fa-${image_saved.is_duplicate ? 'sync-alt' : 'check-circle'} me-2"></i>
                <strong>${image_saved.is_duplicate ? 'Duplicate Image Replaced!' : 'Image Saved!'}</strong> 
                ${image_saved.is_duplicate
                ? 'A similar image was found and replaced in the database.'
                : 'Your image has been added to the database to improve future predictions.'}
                ${image_saved.feature_db_updated ? '<br><small>Feature database updated for similarity matching.</small>' : ''}
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
            </div>
        ` : image_saved && image_saved.is_duplicate && !image_saved.saved ? `
            <div class="alert alert-warning alert-dismissible fade show mt-3">
                <i class="fas fa-exclamation-triangle me-2"></i>
                <strong>Duplicate Image Detected</strong> A similar image already exists in the database.
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
            </div>
        ` : ''}
    `;

    return `
        <div class="progressive-section d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
            <div class="confidence-band confidence-${confidenceTier} mb-0">
                <span class="confidence-pill">${escapeHtml(confidenceLabel)}</span>
                <span class="confidence-meaning">${escapeHtml(confidenceMeaning)}</span>
            </div>
            <div class="quality-chip ${qualityIssues.length === 0 ? 'quality-good' : (qualityIssues.length <= 2 ? 'quality-fair' : 'quality-poor')}">
                <i class="fas fa-camera me-1"></i>${escapeHtml(qualityLabel)}
            </div>
        </div>

        <ul class="nav nav-pills nav-fill result-main-tabs mb-3" id="resultMainTabs" role="tablist">
            <li class="nav-item" role="presentation">
                <button class="nav-link active" id="res-summary-tab" data-bs-toggle="tab" data-bs-target="#res-summary-pane" type="button" role="tab" aria-controls="res-summary-pane" aria-selected="true">
                    <i class="fas fa-chart-pie me-1" aria-hidden="true"></i>${escapeHtml(uiT('tab_overview', 'Summary'))}
                </button>
            </li>
            <li class="nav-item" role="presentation">
                <button class="nav-link" id="res-care-tab" data-bs-toggle="tab" data-bs-target="#res-care-pane" type="button" role="tab" aria-controls="res-care-pane" aria-selected="false">
                    <i class="fas fa-notes-medical me-1" aria-hidden="true"></i>${escapeHtml(uiT('tab_care_plan', 'Care Plan'))}
                </button>
            </li>
            <li class="nav-item" role="presentation">
                <button class="nav-link" id="res-telemetry-tab" data-bs-toggle="tab" data-bs-target="#res-telemetry-pane" type="button" role="tab" aria-controls="res-telemetry-pane" aria-selected="false">
                    <i class="fas fa-microscope me-1" aria-hidden="true"></i>${escapeHtml(uiT('tab_leaf_details', 'Leaf & Details'))}
                </button>
            </li>
        </ul>

        <div class="tab-content" id="resultMainTabContent">
            <div class="tab-pane fade show active" id="res-summary-pane" role="tabpanel" aria-labelledby="res-summary-tab" tabindex="0">
                ${uncertainMode ? `
                    <div class="progressive-section uncertain-card mb-3">
                        <div class="uncertain-title"><i class="fas fa-triangle-exclamation me-2" aria-hidden="true"></i>${escapeHtml(uiT('lbl_manual_review', 'Needs manual review'))}</div>
                        <div class="uncertain-text">${escapeHtml(uiT('msg_manual_review', 'Model confidence is low/uncertain. Upload 1-2 clearer images and verify before treatment decisions.'))}</div>
                    </div>
                ` : ''}
                ${aiHelpHTML}
                <div class="progressive-section">
                    ${overviewHTML}
                </div>
                <div class="progressive-section d-flex flex-wrap gap-2 mt-3">
                    <button class="btn btn-sm btn-outline-success" type="button" onclick="jumpToCareSection()">
                        <i class="fas fa-stethoscope me-1"></i>${escapeHtml(uiT('btn_open_care', 'Open care guide'))}
                    </button>
                    <button class="btn btn-sm btn-outline-secondary" type="button" onclick="openMoreDetails()">
                        <i class="fas fa-microscope me-1"></i>${escapeHtml(uiT('btn_open_details', 'Open details'))}
                    </button>
                </div>
                ${feedbackBar}
            </div>

            <div class="tab-pane fade" id="res-care-pane" role="tabpanel" aria-labelledby="res-care-tab" tabindex="0">
                ${careGuideHTML}
                ${careActionGridHTML}
            </div>

            <div class="tab-pane fade" id="res-telemetry-pane" role="tabpanel" aria-labelledby="res-telemetry-tab" tabindex="0">
                ${telemetryHTML}
                ${labDetailsGridHTML}
                <div class="mt-3">
                    <div class="trust-note">
                        <i class="fas fa-circle-info me-1"></i>${escapeHtml(diseaseData.note || '')}
                    </div>
                    ${nextStepsHTML}
                </div>
            </div>
        </div>

        <div class="text-center mt-3 pt-3 border-top">
            <button class="btn btn-outline-success" onclick="resetUpload()">
                <i class="fas fa-plus me-2"></i>
                ${escapeHtml(uiT('btn_analyze_another', 'Analyze Another Image'))}
            </button>
        </div>

        <div class="mobile-sticky-cta">
            <button class="btn btn-success w-100" onclick="resetUpload()">
                <i class="fas fa-plus me-2"></i>${escapeHtml(uiT('btn_analyze_another', 'Analyze Another Image'))}
            </button>
        </div>
    `;
}

function openMoreDetails() {
    const detailsTab = document.getElementById('res-telemetry-tab');
    if (detailsTab && window.bootstrap?.Tab) {
        window.bootstrap.Tab.getOrCreateInstance(detailsTab).show();
    }
}

function jumpToCareSection() {
    const careTab = document.getElementById('res-care-tab');
    if (careTab && window.bootstrap?.Tab) {
        window.bootstrap.Tab.getOrCreateInstance(careTab).show();
    }
}

function showAlert(message, type = 'info') {
    // Remove existing alerts
    const existingAlerts = document.querySelectorAll('.alert-custom');
    existingAlerts.forEach(alert => alert.remove());

    // Create new alert with ARIA live region
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} alert-dismissible fade show alert-custom`;
    alertDiv.setAttribute('role', 'alert');
    alertDiv.setAttribute('aria-live', 'assertive');
    alertDiv.style.position = 'fixed';
    alertDiv.style.top = '20px';
    alertDiv.style.right = '20px';
    alertDiv.style.zIndex = '9999';
    alertDiv.style.minWidth = '300px';

    alertDiv.innerHTML = `
        ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close alert"></button>
    `;

    document.body.appendChild(alertDiv);

    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (alertDiv.parentNode) {
            alertDiv.remove();
        }
    }, 5000);
}

let currentFeedbackFilter = 'all';
let currentUser = null;
let currentHistoryFilter = 'all';
let userHistoryCache = {};

function updateFeedbackCountBadges(summary) {
    if (!summary) return;
    const total = summary.total || 0;
    const headerBadge = document.getElementById('headerFeedbackCount');
    if (headerBadge) {
        headerBadge.textContent = total;
        headerBadge.classList.toggle('d-none', !total);
    }
    const navBadge = document.getElementById('navFeedbackCount');
    if (navBadge) {
        navBadge.textContent = total;
        navBadge.classList.toggle('d-none', !total);
    }
    const statTotal = document.getElementById('fbStatTotal');
    const statCorrect = document.getElementById('fbStatCorrect');
    const statIncorrect = document.getElementById('fbStatIncorrect');
    const statAcc = document.getElementById('fbStatAccuracy');
    if (statTotal) statTotal.textContent = summary.total ?? 0;
    if (statCorrect) statCorrect.textContent = summary.correct ?? 0;
    if (statIncorrect) statIncorrect.textContent = summary.incorrect ?? 0;
    if (statAcc) {
        statAcc.textContent = summary.accuracy_percent !== null && summary.accuracy_percent !== undefined
            ? `${summary.accuracy_percent}%`
            : '—';
    }
}

function formatFeedbackDate(isoStr) {
    if (!isoStr) return '';
    try {
        const dt = new Date(isoStr);
        return dt.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
    } catch (_e) {
        return isoStr;
    }
}

async function loadFeedbackLog(filterMode = currentFeedbackFilter) {
    currentFeedbackFilter = filterMode || 'all';
    const listEl = document.getElementById('feedbackLogList');
    if (listEl) {
        listEl.innerHTML = '<div class="text-center text-body-secondary py-4"><i class="fas fa-spinner fa-spin me-2"></i>Loading feedback...</div>';
    }

    try {
        const resp = await fetch(`/api/feedback?filter=${encodeURIComponent(currentFeedbackFilter)}&limit=100`);
        const data = await resp.json();
        if (!resp.ok || !data.success) {
            if (listEl) listEl.innerHTML = '<div class="alert alert-warning mb-0">Could not load feedback history.</div>';
            return;
        }

        updateFeedbackCountBadges(data.summary);

        if (!listEl) return;
        const items = Array.isArray(data.items) ? data.items : [];
        if (items.length === 0) {
            listEl.innerHTML = `
                <div class="fb-empty-state">
                    <i class="fas fa-clipboard-list fa-2x text-secondary mb-2" aria-hidden="true"></i>
                    <div class="fw-semibold">No feedback entries here yet</div>
                    <div class="small text-body-secondary">Scan a leaf and click "Yes, Accurate" or "No, Wrong" to build your review log.</div>
                </div>
            `;
            return;
        }

        listEl.innerHTML = items.map(item => {
            const confPct = item.confidence !== null && item.confidence !== undefined
                ? `${Math.round(Number(item.confidence) * 100)}%`
                : '—';
            const statusClass = item.is_correct ? 'fb-badge-correct' : 'fb-badge-incorrect';
            const statusIcon = item.is_correct ? 'fa-check-circle' : 'fa-times-circle';
            const statusText = item.is_correct ? 'Correct' : 'Incorrect';
            return `
                <div class="feedback-log-item ${item.is_correct ? 'fb-item-correct' : 'fb-item-incorrect'}">
                    <div class="d-flex justify-content-between align-items-start gap-2">
                        <div class="d-flex flex-wrap align-items-center gap-2">
                            <span class="fb-status-pill ${statusClass}">
                                <i class="fas ${statusIcon} me-1" aria-hidden="true"></i>${statusText}
                            </span>
                            <strong class="fb-disease-name">${escapeHtml(item.display_name || item.prediction)}</strong>
                            <span class="badge bg-light text-dark border">${escapeHtml(confPct)} conf</span>
                            ${item.plant_type ? `<span class="badge bg-success-subtle text-success border border-success-subtle">${escapeHtml(item.plant_type)}</span>` : ''}
                            ${Number(item.images_analyzed) > 1 ? `<span class="badge bg-info-subtle text-dark border">${escapeHtml(item.images_analyzed)} imgs</span>` : ''}
                            ${item.submitted_by ? `<span class="badge bg-secondary-subtle text-secondary border"><i class="fas fa-user me-1" aria-hidden="true"></i>${escapeHtml(item.submitted_by)}</span>` : ''}
                        </div>
                        <div class="d-flex align-items-center gap-2 flex-shrink-0">
                            <small class="text-body-secondary">${escapeHtml(formatFeedbackDate(item.created_at))}</small>
                            <button type="button" class="btn btn-sm btn-link text-secondary p-0 fb-delete-btn" data-id="${item.id}" title="Delete feedback entry" aria-label="Delete feedback entry">
                                <i class="fas fa-trash-alt" aria-hidden="true"></i>
                            </button>
                        </div>
                    </div>
                    ${item.expected_label ? `
                        <div class="fb-expected-box mt-2">
                            <i class="fas fa-bullseye me-1" aria-hidden="true"></i><strong>Expected / Actual:</strong> ${escapeHtml(item.expected_label)}
                        </div>
                    ` : ''}
                    ${item.notes ? `
                        <div class="fb-notes-text mt-1">
                            <i class="fas fa-sticky-note me-1" aria-hidden="true"></i>${escapeHtml(item.notes)}
                        </div>
                    ` : ''}
                </div>
            `;
        }).join('');
    } catch (_err) {
        if (listEl) listEl.innerHTML = '<div class="alert alert-warning mb-0">Network error loading feedback history.</div>';
    }
}

function openFeedbackLogModal() {
    if (!currentUser || !currentUser.is_admin) {
        openAuthModal('admin');
        return;
    }
    const modalEl = document.getElementById('feedbackLogModal');
    if (!modalEl || !window.bootstrap?.Modal) return;
    window.bootstrap.Modal.getOrCreateInstance(modalEl).show();
    loadFeedbackLog(currentFeedbackFilter);
}

function setupFeedbackSystem() {
    document.addEventListener('click', (e) => {
        if (e.target.closest('.open-feedback-log-btn')) {
            openFeedbackLogModal();
            return;
        }
        const filterBtn = e.target.closest('.fb-filter-btn');
        if (filterBtn) {
            const filter = filterBtn.getAttribute('data-filter') || 'all';
            document.querySelectorAll('.fb-filter-btn').forEach(b => b.classList.remove('active'));
            filterBtn.classList.add('active');
            loadFeedbackLog(filter);
            return;
        }
        const delBtn = e.target.closest('.fb-delete-btn');
        if (delBtn) {
            const id = delBtn.getAttribute('data-id');
            if (!id) return;
            fetch(`/api/feedback/${encodeURIComponent(id)}`, { method: 'DELETE' })
                .then(r => r.json())
                .then(data => {
                    if (data.success) {
                        updateFeedbackCountBadges(data.summary);
                        loadFeedbackLog(currentFeedbackFilter);
                    }
                })
                .catch(() => {});
        }
    });

    const refreshBtn = document.getElementById('refreshFeedbackLogBtn');
    if (refreshBtn) {
        refreshBtn.addEventListener('click', () => loadFeedbackLog(currentFeedbackFilter));
    }
}

function openAuthModal(defaultTab = 'signin') {
    const errBox = document.getElementById('authErrorAlert');
    if (errBox) errBox.classList.add('d-none');
    const modalEl = document.getElementById('authModal');
    if (!modalEl || !window.bootstrap?.Modal) return;
    const tabMap = {
        signin: 'auth-signin-tab',
        register: 'auth-register-tab',
        admin: 'auth-admin-tab'
    };
    const targetTabBtn = document.getElementById(tabMap[defaultTab] || 'auth-signin-tab');
    if (targetTabBtn && window.bootstrap?.Tab) {
        window.bootstrap.Tab.getOrCreateInstance(targetTabBtn).show();
    }
    window.bootstrap.Modal.getOrCreateInstance(modalEl).show();
}

function applyAuthUIState(user) {
    currentUser = user || null;
    const loginBtn = document.getElementById('navLoginBtn');
    const userMenu = document.getElementById('navUserMenu');
    const userBtn = document.getElementById('navUserBtn');
    const userNameEl = document.getElementById('navUserName');
    const userIcon = document.getElementById('navUserIcon');
    const navAdminItem = document.getElementById('navAdminFeedbackItem');
    const adminHeaderBtn = document.getElementById('openFeedbackLogHeaderBtn');
    const historyHeaderBtn = document.getElementById('openUserHistoryHeaderBtn');

    if (currentUser) {
        if (loginBtn) loginBtn.classList.add('d-none');
        if (userMenu) userMenu.classList.remove('d-none');
        if (userNameEl) {
            userNameEl.textContent = currentUser.is_admin ? `Admin (${currentUser.username})` : (currentUser.display_name || currentUser.username);
        }
        if (userIcon) {
            userIcon.className = currentUser.is_admin ? 'fas fa-shield-halved me-1' : 'fas fa-user-check me-1';
        }
        if (userBtn) {
            userBtn.classList.toggle('btn-warning', !currentUser.is_admin);
            userBtn.classList.toggle('text-dark', !currentUser.is_admin);
            userBtn.classList.toggle('btn-light', Boolean(currentUser.is_admin));
            userBtn.classList.toggle('text-danger', Boolean(currentUser.is_admin));
        }
        if (navAdminItem) navAdminItem.classList.toggle('d-none', !currentUser.is_admin);
        if (adminHeaderBtn) adminHeaderBtn.classList.toggle('d-none', !currentUser.is_admin);
        if (historyHeaderBtn) historyHeaderBtn.classList.remove('d-none');

        document.querySelectorAll('.admin-feedback-inline-link').forEach(el => {
            el.classList.toggle('d-none', !currentUser.is_admin);
        });

        if (currentUser.is_admin) {
            fetch('/api/feedback?limit=1')
                .then(r => r.ok ? r.json() : null)
                .then(data => {
                    if (data && data.success && data.summary) {
                        updateFeedbackCountBadges(data.summary);
                    }
                })
                .catch(() => {});
        }
    } else {
        if (loginBtn) loginBtn.classList.remove('d-none');
        if (userMenu) userMenu.classList.add('d-none');
        if (navAdminItem) navAdminItem.classList.add('d-none');
        if (adminHeaderBtn) adminHeaderBtn.classList.add('d-none');
        if (historyHeaderBtn) historyHeaderBtn.classList.add('d-none');
        document.querySelectorAll('.admin-feedback-inline-link').forEach(el => el.classList.add('d-none'));
    }
}

async function refreshAuthState() {
    try {
        const resp = await fetch('/api/auth/me');
        const data = await resp.json();
        if (resp.ok && data.success) {
            applyAuthUIState(data.authenticated ? data.user : null);
        }
    } catch (_err) {
        applyAuthUIState(null);
    }
}

async function handleAuthSubmit(url, payload, formEl) {
    const errBox = document.getElementById('authErrorAlert');
    if (errBox) errBox.classList.add('d-none');
    const submitBtn = formEl ? formEl.querySelector('button[type="submit"]') : null;
    if (submitBtn) submitBtn.disabled = true;

    try {
        const resp = await fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
            applyAuthUIState(data.user);
            const modalEl = document.getElementById('authModal');
            if (modalEl && window.bootstrap?.Modal) {
                window.bootstrap.Modal.getOrCreateInstance(modalEl).hide();
            }
            if (formEl) formEl.reset();
            showAlert(
                data.user && data.user.is_admin
                    ? 'Signed in as Admin. You can now review the Feedback Log.'
                    : `Signed in as ${data.user?.display_name || data.user?.username || 'user'}. Your scans and searches will now be saved.`,
                'success'
            );
        } else if (errBox) {
            errBox.textContent = data.error || 'Authentication failed.';
            errBox.classList.remove('d-none');
        }
    } catch (_err) {
        if (errBox) {
            errBox.textContent = 'Network error. Please try again.';
            errBox.classList.remove('d-none');
        }
    } finally {
        if (submitBtn) submitBtn.disabled = false;
    }
}

async function loadUserHistory(typeFilter = currentHistoryFilter) {
    currentHistoryFilter = typeFilter || 'all';
    const listEl = document.getElementById('userHistoryList');
    if (listEl) {
        listEl.innerHTML = '<div class="text-center text-body-secondary py-4"><i class="fas fa-spinner fa-spin me-2"></i>Loading your history...</div>';
    }

    try {
        const resp = await fetch(`/api/history?type=${encodeURIComponent(currentHistoryFilter)}&limit=80`);
        const data = await resp.json();
        if (!resp.ok || !data.success) {
            if (listEl) listEl.innerHTML = '<div class="alert alert-warning mb-0">Please sign in to view your history.</div>';
            return;
        }

        const sum = data.summary || {};
        const totalEl = document.getElementById('histStatTotal');
        const scansEl = document.getElementById('histStatScans');
        const searchesEl = document.getElementById('histStatSearches');
        if (totalEl) totalEl.textContent = sum.total ?? 0;
        if (scansEl) scansEl.textContent = sum.scans ?? 0;
        if (searchesEl) searchesEl.textContent = sum.searches ?? 0;

        if (!listEl) return;
        const items = Array.isArray(data.items) ? data.items : [];
        userHistoryCache = {};
        if (items.length === 0) {
            listEl.innerHTML = `
                <div class="fb-empty-state">
                    <i class="fas fa-clock-rotate-left fa-2x text-secondary mb-2" aria-hidden="true"></i>
                    <div class="fw-semibold">No saved activity yet</div>
                    <div class="small text-body-secondary">Scan a leaf or search the Database while signed in to save your history here.</div>
                </div>
            `;
            return;
        }

        listEl.innerHTML = items.map(item => {
            userHistoryCache[String(item.id)] = item;
            if (item.entry_type === 'search') {
                return `
                    <div class="feedback-log-item fb-item-search">
                        <div class="d-flex justify-content-between align-items-start gap-2">
                            <div class="d-flex flex-wrap align-items-center gap-2">
                                <span class="fb-status-pill fb-badge-search">
                                    <i class="fas fa-search me-1" aria-hidden="true"></i>Search
                                </span>
                                <strong class="fb-disease-name">${escapeHtml(item.title)}</strong>
                                <span class="badge bg-light text-dark border">${escapeHtml(item.result_count ?? 0)} matches</span>
                            </div>
                            <div class="d-flex align-items-center gap-2 flex-shrink-0">
                                <small class="text-body-secondary">${escapeHtml(formatFeedbackDate(item.created_at))}</small>
                                <button type="button" class="btn btn-sm btn-link text-secondary p-0 hist-delete-btn" data-id="${item.id}" title="Delete entry" aria-label="Delete entry">
                                    <i class="fas fa-trash-alt" aria-hidden="true"></i>
                                </button>
                            </div>
                        </div>
                        <div class="mt-2">
                            <button type="button" class="btn btn-sm btn-outline-primary hist-run-search-btn" data-id="${item.id}">
                                <i class="fas fa-arrow-right me-1" aria-hidden="true"></i>Open Search in Database
                            </button>
                        </div>
                    </div>
                `;
            }

            const confPct = item.confidence !== null && item.confidence !== undefined
                ? `${Math.round(Number(item.confidence) * 100)}%`
                : '—';
            const statusClass = item.is_healthy ? 'fb-badge-correct' : 'fb-badge-incorrect';
            const statusText = item.is_healthy ? 'Healthy' : 'Issue Detected';
            return `
                <div class="feedback-log-item ${item.is_healthy ? 'fb-item-correct' : 'fb-item-incorrect'}">
                    <div class="d-flex justify-content-between align-items-start gap-2">
                        <div class="d-flex flex-wrap align-items-center gap-2">
                            <span class="fb-status-pill ${statusClass}">
                                <i class="fas fa-leaf me-1" aria-hidden="true"></i>${statusText}
                            </span>
                            <strong class="fb-disease-name">${escapeHtml(item.title)}</strong>
                            <span class="badge bg-light text-dark border">${escapeHtml(confPct)} conf</span>
                            ${item.plant_type ? `<span class="badge bg-success-subtle text-success border border-success-subtle">${escapeHtml(item.plant_type)}</span>` : ''}
                            ${Number(item.images_analyzed) > 1 ? `<span class="badge bg-info-subtle text-dark border">${escapeHtml(item.images_analyzed)} imgs</span>` : ''}
                        </div>
                        <div class="d-flex align-items-center gap-2 flex-shrink-0">
                            <small class="text-body-secondary">${escapeHtml(formatFeedbackDate(item.created_at))}</small>
                            <button type="button" class="btn btn-sm btn-link text-secondary p-0 hist-delete-btn" data-id="${item.id}" title="Delete entry" aria-label="Delete entry">
                                <i class="fas fa-trash-alt" aria-hidden="true"></i>
                            </button>
                        </div>
                    </div>
                    ${item.result_data ? `
                        <div class="mt-2">
                            <button type="button" class="btn btn-sm btn-outline-success hist-view-scan-btn" data-id="${item.id}">
                                <i class="fas fa-eye me-1" aria-hidden="true"></i>View Full Result
                            </button>
                        </div>
                    ` : ''}
                </div>
            `;
        }).join('');
    } catch (_err) {
        if (listEl) listEl.innerHTML = '<div class="alert alert-warning mb-0">Network error loading history.</div>';
    }
}

function openUserHistoryModal() {
    if (!currentUser) {
        openAuthModal('signin');
        return;
    }
    const modalEl = document.getElementById('userHistoryModal');
    if (!modalEl || !window.bootstrap?.Modal) return;
    window.bootstrap.Modal.getOrCreateInstance(modalEl).show();
    loadUserHistory(currentHistoryFilter);
}

function setupAuthAndHistory() {
    const loginBtn = document.getElementById('navLoginBtn');
    if (loginBtn) {
        loginBtn.addEventListener('click', () => openAuthModal('signin'));
    }

    const userLoginForm = document.getElementById('userLoginForm');
    if (userLoginForm) {
        userLoginForm.addEventListener('submit', (e) => {
            e.preventDefault();
            handleAuthSubmit('/api/auth/login', {
                username: document.getElementById('loginUsername')?.value.trim() || '',
                password: document.getElementById('loginPassword')?.value || '',
                mode: 'user'
            }, userLoginForm);
        });
    }

    const userRegisterForm = document.getElementById('userRegisterForm');
    if (userRegisterForm) {
        userRegisterForm.addEventListener('submit', (e) => {
            e.preventDefault();
            handleAuthSubmit('/api/auth/register', {
                username: document.getElementById('regUsername')?.value.trim() || '',
                display_name: document.getElementById('regDisplayName')?.value.trim() || '',
                password: document.getElementById('regPassword')?.value || ''
            }, userRegisterForm);
        });
    }

    const adminOtpReqForm = document.getElementById('adminOtpRequestForm');
    const adminOtpVerifyForm = document.getElementById('adminOtpVerifyForm');
    const adminOtpStatus = document.getElementById('adminOtpStatus');

    document.addEventListener('click', (e) => {
        const toggleBtn = e.target.closest('.toggle-password-btn');
        if (!toggleBtn) return;
        const targetId = toggleBtn.getAttribute('data-target');
        const inputEl = targetId ? document.getElementById(targetId) : null;
        if (!inputEl) return;
        const showing = inputEl.type === 'text';
        inputEl.type = showing ? 'password' : 'text';
        toggleBtn.setAttribute('aria-pressed', showing ? 'false' : 'true');
        toggleBtn.setAttribute('aria-label', showing ? 'Show password' : 'Hide password');
        const icon = toggleBtn.querySelector('i');
        if (icon) {
            icon.classList.toggle('fa-eye', showing);
            icon.classList.toggle('fa-eye-slash', !showing);
        }
    });

    const authTabs = document.getElementById('authTabs');
    if (authTabs) {
        authTabs.addEventListener('shown.bs.tab', () => {
            const errBox = document.getElementById('authErrorAlert');
            if (errBox) errBox.classList.add('d-none');
        });
    }

    if (adminOtpReqForm) {
        adminOtpReqForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const errBox = document.getElementById('authErrorAlert');
            if (errBox) errBox.classList.add('d-none');
            if (adminOtpStatus) adminOtpStatus.classList.add('d-none');
            const sendBtn = document.getElementById('sendAdminOtpBtn');
            const email = document.getElementById('adminEmailInput')?.value.trim() || '';
            if (sendBtn) sendBtn.disabled = true;
            try {
                const resp = await fetch('/api/auth/admin/request-code', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email })
                });
                const data = await resp.json();
                if (resp.ok && data.success) {
                    if (adminOtpStatus) {
                        adminOtpStatus.textContent = data.message || 'Verification code sent to your Gmail.';
                        adminOtpStatus.classList.remove('d-none');
                    }
                    document.getElementById('adminOtpInput')?.focus();
                } else if (errBox) {
                    errBox.textContent = data.error || 'Could not send verification code.';
                    errBox.classList.remove('d-none');
                }
            } catch (_err) {
                if (errBox) {
                    errBox.textContent = 'Network error sending verification code.';
                    errBox.classList.remove('d-none');
                }
            } finally {
                if (sendBtn) sendBtn.disabled = false;
            }
        });
    }

    if (adminOtpVerifyForm) {
        adminOtpVerifyForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const email = document.getElementById('adminEmailInput')?.value.trim() || '';
            const code = document.getElementById('adminOtpInput')?.value.trim() || '';
            await handleAuthSubmit('/api/auth/admin/verify-code', { email, code }, adminOtpVerifyForm);
            if (currentUser && currentUser.is_admin && adminOtpStatus) {
                adminOtpStatus.classList.add('d-none');
            }
        });
    }

    const logoutBtn = document.getElementById('navLogoutBtn');
    if (logoutBtn) {
        logoutBtn.addEventListener('click', async () => {
            await fetch('/api/auth/logout', { method: 'POST' }).catch(() => {});
            applyAuthUIState(null);
            showAlert('Signed out.', 'info');
        });
    }

    const clearHistoryBtn = document.getElementById('clearUserHistoryBtn');
    if (clearHistoryBtn) {
        clearHistoryBtn.addEventListener('click', async () => {
            const resp = await fetch('/api/history', { method: 'DELETE' }).catch(() => null);
            if (resp && resp.ok) {
                loadUserHistory(currentHistoryFilter);
            }
        });
    }

    document.addEventListener('click', (e) => {
        if (e.target.closest('.open-user-history-btn')) {
            openUserHistoryModal();
            return;
        }
        const histFilterBtn = e.target.closest('.hist-filter-btn');
        if (histFilterBtn) {
            const typeVal = histFilterBtn.getAttribute('data-type') || 'all';
            document.querySelectorAll('.hist-filter-btn').forEach(b => b.classList.remove('active'));
            histFilterBtn.classList.add('active');
            loadUserHistory(typeVal);
            return;
        }
        const delHistBtn = e.target.closest('.hist-delete-btn');
        if (delHistBtn) {
            const id = delHistBtn.getAttribute('data-id');
            if (!id) return;
            fetch(`/api/history/${encodeURIComponent(id)}`, { method: 'DELETE' })
                .then(r => r.ok ? loadUserHistory(currentHistoryFilter) : null)
                .catch(() => {});
            return;
        }
        const viewScanBtn = e.target.closest('.hist-view-scan-btn');
        if (viewScanBtn) {
            const item = userHistoryCache[viewScanBtn.getAttribute('data-id')];
            if (item && item.result_data) {
                const modalEl = document.getElementById('userHistoryModal');
                if (modalEl && window.bootstrap?.Modal) {
                    window.bootstrap.Modal.getOrCreateInstance(modalEl).hide();
                }
                lastAnalyzedImageSrc = null;
                lastAnalyzedImageName = '';
                switchWorkspace('predict', true);
                displayResults(item.result_data);
            }
            return;
        }
        const runSearchBtn = e.target.closest('.hist-run-search-btn');
        if (runSearchBtn) {
            const item = userHistoryCache[runSearchBtn.getAttribute('data-id')];
            if (item) {
                const modalEl = document.getElementById('userHistoryModal');
                if (modalEl && window.bootstrap?.Modal) {
                    window.bootstrap.Modal.getOrCreateInstance(modalEl).hide();
                }
                switchWorkspace('library', true);
                const inp = document.getElementById('dbSearchInput');
                const cropSel = document.getElementById('dbCropSelect');
                if (inp) inp.value = item.search_query || '';
                if (cropSel) cropSel.value = item.search_crop || '';
                searchDiseaseLibrary(item.search_query || '', item.search_crop || '', false);
            }
        }
    });

    refreshAuthState();
}

async function submitPredictionFeedback(opts) {
    const {
        isCorrect,
        prediction,
        displayName = '',
        confidence = 0,
        imagesAnalyzed = 1,
        expectedLabel = null,
        notes = null,
        clickedBtn = null
    } = opts || {};

    const feedbackButtons = document.querySelectorAll('#feedbackBar .feedback-btn');
    const submitCorrBtn = document.getElementById('submitCorrectionBtn');
    feedbackButtons.forEach(b => { b.disabled = true; });
    if (submitCorrBtn) submitCorrBtn.disabled = true;

    try {
        const knowPlantName = document.getElementById('knowPlantName');
        const plantTypeInput = document.getElementById('plantType');
        const plantType = (knowPlantName && knowPlantName.checked && plantTypeInput && plantTypeInput.value.trim())
            ? plantTypeInput.value.trim()
            : null;

        const payload = {
            is_correct: !!isCorrect,
            prediction: prediction,
            display_name: displayName || prediction,
            confidence: confidence,
            images_analyzed: imagesAnalyzed,
            expected_label: expectedLabel,
            notes: notes,
            plant_type: plantType
        };

        const resp = await fetch('/api/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
            if (clickedBtn) {
                clickedBtn.classList.add(isCorrect ? 'is-selected-yes' : 'is-selected-no');
            }
            const tray = document.getElementById('feedbackCorrectionTray');
            if (tray) tray.classList.add('d-none');

            const statusEl = document.getElementById('feedbackSavedStatus');
            if (statusEl) {
                statusEl.className = `feedback-saved-pill ${isCorrect ? 'saved-yes' : 'saved-no'}`;
                statusEl.innerHTML = isCorrect
                    ? '<i class="fas fa-check-circle me-1"></i>Saved as Correct'
                    : `<i class="fas fa-exclamation-circle me-1"></i>Saved as Incorrect${expectedLabel ? ` (${escapeHtml(expectedLabel)})` : ''}`;
                statusEl.classList.remove('d-none');
            }
            if (data.summary) {
                updateFeedbackCountBadges(data.summary);
            }
            showAlert('Feedback saved to your review log!', 'success');
        } else {
            feedbackButtons.forEach(b => { b.disabled = false; });
            if (submitCorrBtn) submitCorrBtn.disabled = false;
            showAlert(data.error || 'Could not save feedback.', 'warning');
        }
    } catch (_err) {
        feedbackButtons.forEach(b => { b.disabled = false; });
        if (submitCorrBtn) submitCorrBtn.disabled = false;
        showAlert('Could not send feedback (network error).', 'warning');
    }
}

// Utility function to format file size
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// Add some interactive animations
document.addEventListener('scroll', function () {
    const cards = document.querySelectorAll('.feature-card, .card');
    cards.forEach(card => {
        const cardTop = card.getBoundingClientRect().top;
        const cardVisible = 150;

        if (cardTop < window.innerHeight - cardVisible) {
            card.classList.add('fade-in');
        }
    });
});

// Plant suggestion functions
function showPlantSuggestions() {
    const suggestions = document.getElementById('plantSuggestions');
    if (suggestions) {
        suggestions.classList.remove('d-none');
        suggestions.style.opacity = '0';
        suggestions.style.transform = 'translateY(-10px)';
        setTimeout(() => {
            suggestions.style.transition = 'all 0.3s ease';
            suggestions.style.opacity = '1';
            suggestions.style.transform = 'translateY(0)';
        }, 50);
    }
}

function hidePlantSuggestions() {
    // Delay hiding to allow clicking or tabbing into suggestions
    setTimeout(() => {
        const suggestions = document.getElementById('plantSuggestions');
        const active = document.activeElement;
        if (suggestions && suggestions.contains(active)) {
            return;
        }
        if (suggestions) {
            suggestions.style.transition = 'all 0.3s ease';
            suggestions.style.opacity = '0';
            suggestions.style.transform = 'translateY(-10px)';
            setTimeout(() => {
                suggestions.classList.add('d-none');
            }, 300);
        }
    }, 200);
}

function filterPlantSuggestions() {
    const input = document.getElementById('plantType');
    const suggestions = document.getElementById('plantSuggestions');

    if (!input || !suggestions) return;

    const filter = input.value.toLowerCase();

    if (filter.length > 0) {
        suggestions.classList.remove('d-none');
        suggestions.style.opacity = '0';
        suggestions.style.transform = 'translateY(-10px)';

        setTimeout(() => {
            suggestions.style.transition = 'all 0.3s ease';
            suggestions.style.opacity = '1';
            suggestions.style.transform = 'translateY(0)';
        }, 50);

        // Filter suggestion buttons with animation
        const suggestionButtons = document.querySelectorAll('.plant-suggestion');
        suggestionButtons.forEach((button, index) => {
            const plantName = button.dataset.plant.toLowerCase();
            if (plantName.includes(filter)) {
                button.style.display = 'inline-block';
                button.style.opacity = '0';
                button.style.transform = 'scale(0.8)';

                setTimeout(() => {
                    button.style.transition = 'all 0.3s cubic-bezier(0.4, 0, 0.2, 1)';
                    button.style.opacity = '1';
                    button.style.transform = 'scale(1)';
                }, index * 50);
            } else {
                button.style.transition = 'all 0.2s ease';
                button.style.opacity = '0';
                button.style.transform = 'scale(0.8)';
                setTimeout(() => {
                    button.style.display = 'none';
                }, 200);
            }
        });
    } else {
        // Show all suggestions when input is empty
        const suggestionButtons = document.querySelectorAll('.plant-suggestion');
        suggestionButtons.forEach((button, index) => {
            button.style.display = 'inline-block';
            button.style.opacity = '0';
            button.style.transform = 'scale(0.8)';

            setTimeout(() => {
                button.style.transition = 'all 0.3s cubic-bezier(0.4, 0, 0.2, 1)';
                button.style.opacity = '1';
                button.style.transform = 'scale(1)';
            }, index * 30);
        });
    }
}

// Removed sound effects and haptic feedback for better performance

// Enhanced button interactions (sound effects removed)
document.addEventListener('click', function (e) {
    // Button click animations only
    if (e.target.classList.contains('btn') || e.target.closest('.btn')) {
        // Visual feedback only
    }

    if (e.target.classList.contains('plant-suggestion')) {
        // Visual feedback only
    }
});

// Enhanced form interactions (sound effects removed)
document.addEventListener('input', function (e) {
    if (e.target.id === 'plantType') {
        // Visual feedback only
    }
});

// Add keyboard shortcuts (sound effects removed)
document.addEventListener('keydown', function (e) {
    // Ctrl/Cmd + O to open file dialog
    if ((e.ctrlKey || e.metaKey) && e.key === 'o') {
        e.preventDefault();
        document.getElementById('imageInput').click();
    }

    // Escape to close AgriBot side panel first, else reset upload
    if (e.key === 'Escape') {
        if (agribotSideOpen) {
            closeAgriBotDrawer(false);
            return;
        }
        const resultsVisible = !document.getElementById('results')?.classList.contains('d-none');
        const previewVisible = !document.getElementById('imagePreview')?.classList.contains('d-none');
        if (selectedImageFile || resultsVisible || previewVisible) {
            resetUpload();
        }
    }

    // Enter to predict (when focused on predict button)
    if (e.key === 'Enter' && e.target.id === 'predictBtn') {
        e.preventDefault();
        handlePrediction();
    }
});

function setupLanguageControls() {
    if (!window.CropI18n) return;
    const saved = window.CropI18n.getCurrentLanguage();
    window.CropI18n.applyLanguage(saved);
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        try { window.speechSynthesis.getVoices(); } catch (_) {}
    }

    const langSelect = document.getElementById('languageSelector');
    if (langSelect) {
        langSelect.value = saved;
        langSelect.addEventListener('change', async (e) => {
            const nextLang = e.target.value || 'en';
            window.CropI18n.applyLanguage(nextLang);
            stopSpeechSummary();

            // Refresh crop filter options & library cards in chosen language
            const cropSelect = document.getElementById('dbCropSelect');
            if (cropSelect) {
                Array.from(cropSelect.options).forEach((opt) => {
                    if (opt.value) {
                        opt.textContent = window.CropI18n.translateCropName(opt.value, nextLang);
                    }
                });
            }
            const dbInput = document.getElementById('dbSearchInput');
            searchDiseaseLibrary(dbInput ? dbInput.value.trim() : '', cropSelect ? cropSelect.value : '');

            // Live re-render active prediction card in chosen language
            const resultsDiv = document.getElementById('results');
            const predictionResult = document.getElementById('predictionResult');
            if (lastPredictionResult && resultsDiv && predictionResult && !resultsDiv.classList.contains('d-none')) {
                try {
                    const resp = await fetch('/api/localize_prediction', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ result: lastPredictionResult, language: nextLang })
                    });
                    const data = await resp.json();
                    if (resp.ok && data.success && data.result) {
                        lastPredictionResult = data.result;
                        predictionResult.innerHTML = createResultsHTML(lastPredictionResult);
                        revealProgressiveSections(predictionResult);
                    } else {
                        predictionResult.innerHTML = createResultsHTML(lastPredictionResult);
                        revealProgressiveSections(predictionResult);
                    }
                } catch (_err) {
                    predictionResult.innerHTML = createResultsHTML(lastPredictionResult);
                    revealProgressiveSections(predictionResult);
                }
            }

            // Refresh AgriBot greeting in chosen language
            sendAgriBotMessage('', true);
        });
    }
}

function formatBotMarkdown(text) {
    const escaped = escapeHtml(text || '');
    return escaped
        .replace(/^###\s+(.+)$/gm, '<strong class="d-block mt-2">$1</strong>')
        .replace(/^##\s+(.+)$/gm, '<strong class="d-block mt-2">$1</strong>')
        .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.+?)\*/g, '<em>$1</em>')
        .replace(/\n- /g, '<br>&bull; ')
        .replace(/\n/g, '<br>');
}

function appendChatMessage(role, text, engineLabel = '') {
    const container = document.getElementById('chatMessages');
    if (!container) return;
    const div = document.createElement('div');
    div.className = `chat-msg ${role === 'user' ? 'chat-bubble-user' : 'chat-bubble-bot'}`;
    const author = role === 'user' ? 'You' : (engineLabel ? `AgriBot AI (${engineLabel})` : 'AgriBot AI');
    const icon = role === 'user' ? 'fa-user' : 'fa-robot';
    div.innerHTML = `
        <div class="chat-author"><i class="fas ${icon} me-1" aria-hidden="true"></i>${escapeHtml(author)}</div>
        <div class="chat-body">${role === 'user' ? escapeHtml(text) : formatBotMarkdown(text)}</div>
    `;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
}

function updateAiEngineBadge(label) {
    const badge = document.getElementById('aiEngineBadge');
    if (badge && label) {
        badge.textContent = `AI: ${label}`;
    }
}

function renderChatSuggestions(suggestions) {
    const box = document.getElementById('chatSuggestions');
    if (!box || !Array.isArray(suggestions) || suggestions.length === 0) return;
    box.innerHTML = suggestions.map(q =>
        `<button type="button" class="btn btn-sm btn-outline-success chat-chip">${escapeHtml(q)}</button>`
    ).join('');
}

async function sendAgriBotMessage(messageText, silentEmpty = false) {
    const lang = window.CropI18n ? window.CropI18n.getCurrentLanguage() : 'en';
    const trimmed = String(messageText || '').trim();
    if (!silentEmpty && !trimmed) return;
    if (!silentEmpty) {
        appendChatMessage('user', trimmed);
    }

    let provider = 'auto';
    let apiKey = '';
    try {
        provider = localStorage.getItem('cropAiProvider') || 'auto';
        apiKey = localStorage.getItem('cropAiApiKey') || '';
    } catch (_) {}

    try {
        const resp = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: trimmed,
                language: lang,
                context: lastPredictionContext || {},
                history: chatHistory.slice(-8),
                provider: provider,
                api_key: apiKey
            })
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
            if (data.engine_label) updateAiEngineBadge(data.engine_label);
            appendChatMessage('bot', data.reply, !silentEmpty ? (data.engine_label || '') : '');
            if (!silentEmpty && trimmed && data.reply) {
                chatHistory.push({ role: 'user', content: trimmed });
                chatHistory.push({ role: 'assistant', content: data.reply });
                if (chatHistory.length > 16) chatHistory = chatHistory.slice(-16);
            }
            if (Array.isArray(data.suggested_followups)) {
                renderChatSuggestions(data.suggested_followups);
            }
        } else {
            appendChatMessage('bot', data.error || 'Unable to generate response right now.');
        }
    } catch (_err) {
        appendChatMessage('bot', 'Network error contacting AgriBot.');
    }
}

function setupAgriBot() {
    const form = document.getElementById('chatForm');
    const input = document.getElementById('chatInput');
    const suggestionsBox = document.getElementById('chatSuggestions');
    const toggleBtn = document.getElementById('toggleAiSettingsBtn');
    const drawer = document.getElementById('aiSettingsDrawer');
    const providerSelect = document.getElementById('aiProviderSelect');
    const keyInput = document.getElementById('aiApiKeyInput');
    const saveAiBtn = document.getElementById('saveAiSettingsBtn');

    try {
        if (providerSelect) providerSelect.value = localStorage.getItem('cropAiProvider') || 'auto';
        if (keyInput) keyInput.value = localStorage.getItem('cropAiApiKey') || '';
    } catch (_) {}

    if (toggleBtn && drawer) {
        toggleBtn.addEventListener('click', () => {
            drawer.classList.toggle('d-none');
        });
    }
    if (saveAiBtn) {
        saveAiBtn.addEventListener('click', async () => {
            const p = providerSelect ? providerSelect.value : 'auto';
            const k = keyInput ? keyInput.value.trim() : '';
            try {
                localStorage.setItem('cropAiProvider', p);
                localStorage.setItem('cropAiApiKey', k);
            } catch (_) {}
            if (drawer) drawer.classList.add('d-none');
            const label = p === 'gemini' && k ? 'Gemini 2.5 Flash' : (p === 'groq' && k ? 'Groq Llama-3.3-70B' : 'Auto / Local Qwen2.5');
            updateAiEngineBadge(label);
            showAlert('AI assistant settings saved.', 'success');
        });
    }

    fetch('/api/chat/status').then(r => r.ok ? r.json() : null).then(d => {
        if (d && d.success && d.label) {
            let p = 'auto', k = '';
            try { p = localStorage.getItem('cropAiProvider') || 'auto'; k = localStorage.getItem('cropAiApiKey') || ''; } catch (_) {}
            if (p === 'gemini' && k) updateAiEngineBadge('Gemini 2.5 Flash');
            else if (p === 'groq' && k) updateAiEngineBadge('Groq Llama-3.3-70B');
            else updateAiEngineBadge(d.label);
        }
    }).catch(() => {});

    if (form && input) {
        form.addEventListener('submit', (e) => {
            e.preventDefault();
            const q = input.value.trim();
            if (!q) return;
            input.value = '';
            sendAgriBotMessage(q, false);
        });
    }

    if (suggestionsBox) {
        suggestionsBox.addEventListener('click', (e) => {
            const chip = e.target.closest('.chat-chip');
            if (!chip) return;
            sendAgriBotMessage(chip.textContent.trim(), false);
        });
    }

    // Delegate click on "Ask AgriBot" inside prediction results -> open floating drawer
    document.addEventListener('click', (e) => {
        const btn = e.target.closest('#askAgriBotBtn');
        if (!btn) return;
        openAgriBotDrawer();
        const diseaseKey = btn.getAttribute('data-disease') || '';
        const prompt = diseaseKey && diseaseKey !== 'Unknown___Needs_Review'
            ? `Tell me about ${diseaseKey.replace(/___/g, ' ').replace(/_/g, ' ')} treatment and prevention`
            : 'Explain my scanned leaf confidence and what to do next';
        sendAgriBotMessage(prompt, false);
    });
}

async function searchDiseaseLibrary(query = '', crop = '', trackSearch = false) {
    const grid = document.getElementById('dbResultsGrid');
    const meta = document.getElementById('dbResultsMeta');
    const cropSelect = document.getElementById('dbCropSelect');
    if (!grid) return;

    try {
        const activeLang = window.CropI18n ? window.CropI18n.getCurrentLanguage() : 'en';
        const params = new URLSearchParams();
        if (query) params.set('q', query);
        if (crop) params.set('crop', crop);
        if (trackSearch && (query || crop)) params.set('track', '1');
        params.set('language', activeLang);
        params.set('limit', '12');

        const resp = await fetch(`/api/diseases/search?${params.toString()}`);
        const data = await resp.json();
        if (!resp.ok || !data.success) return;

        if (cropSelect && cropSelect.options.length <= 1 && Array.isArray(data.crops)) {
            data.crops.forEach(c => {
                const opt = document.createElement('option');
                opt.value = c;
                opt.textContent = window.CropI18n ? window.CropI18n.translateCropName(c, activeLang) : c;
                cropSelect.appendChild(opt);
            });
        }

        if (meta) {
            meta.textContent = uiT('db_meta_fmt', 'Showing {count} of {total} disease guides ({crops} crops supported by AI leaf scanner).')
                .replace('{count}', data.count)
                .replace('{total}', data.total_database_diseases)
                .replace('{crops}', (data.trained_crops || []).length);
        }

        const items = Array.isArray(data.results) ? data.results : [];
        if (items.length === 0) {
            grid.innerHTML = `<div class="col-12"><div class="alert alert-light border">${escapeHtml(uiT('db_no_matches', 'No matching diseases found. Try another keyword like "rust", "blight", "mango", or "rice".'))}</div></div>`;
            return;
        }

        grid.innerHTML = items.map(item => {
            const cropLabel = item.crop_type || 'Crop';
            const symp = Array.isArray(item.symptoms) && item.symptoms.length ? item.symptoms[0] : '';
            return `
                <div class="col-md-6 col-lg-4">
                    <div class="card db-card">
                        <div class="card-body d-flex flex-column">
                            <div class="d-flex justify-content-between align-items-start gap-2 mb-2">
                                <span class="badge bg-success-subtle text-success border border-success-subtle">${escapeHtml(cropLabel)}</span>
                                <span class="badge bg-light text-dark border">${escapeHtml(item.problem_type || 'Guide')}</span>
                            </div>
                            <h3 class="h6 mb-1">${escapeHtml(item.name || item.key)}</h3>
                            <p class="small text-body-secondary mb-2">${escapeHtml(item.description || '')}</p>
                            ${symp ? `<p class="small mb-2"><strong>${escapeHtml(uiT('db_symptom_prefix', 'Symptom:'))}</strong> ${escapeHtml(symp)}</p>` : ''}
                            <button type="button" class="btn btn-sm btn-outline-success mt-auto db-ask-btn" data-disease-name="${escapeHtml(item.name || item.key)}">
                                <i class="fas fa-comments me-1" aria-hidden="true"></i>${escapeHtml(uiT('btn_ask_bot', 'Ask AgriBot'))}
                            </button>
                        </div>
                    </div>
                </div>
            `;
        }).join('');
    } catch (_err) {
        if (meta) meta.textContent = 'Could not load disease library.';
    }
}

function setupDiseaseLibrary() {
    const form = document.getElementById('dbSearchForm');
    const input = document.getElementById('dbSearchInput');
    const cropSelect = document.getElementById('dbCropSelect');
    const grid = document.getElementById('dbResultsGrid');

    if (form) {
        form.addEventListener('submit', (e) => {
            e.preventDefault();
            searchDiseaseLibrary(input ? input.value.trim() : '', cropSelect ? cropSelect.value : '', true);
        });
    }
    if (cropSelect) {
        cropSelect.addEventListener('change', () => {
            searchDiseaseLibrary(input ? input.value.trim() : '', cropSelect.value, Boolean(cropSelect.value || (input && input.value.trim())));
        });
    }
    if (grid) {
        grid.addEventListener('click', (e) => {
            const btn = e.target.closest('.db-ask-btn');
            if (!btn) return;
            const dname = btn.getAttribute('data-disease-name') || '';
            openAgriBotDrawer();
            sendAgriBotMessage(dname, false);
        });
    }
    searchDiseaseLibrary('', '');
}


