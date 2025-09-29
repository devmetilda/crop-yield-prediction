// Crop Yield Prediction Frontend JavaScript
// ==========================================

// Available crop types (from the trained model)
const AVAILABLE_CROPS = [
    'Arecanut', 'Arhar', 'Bajra', 'Banana', 'Barley', 'Black pepper', 'Cardamom',
    'Castor seed', 'Cereals', 'Coarse Cereals', 'Coconut', 'Coffee', 'Coriander',
    'Cotton seed', 'Cotton(lint)', 'Dry chilies', 'Dry ginger', 'Garlic', 'Gram',
    'Groundnut', 'Jowar', 'Jute', 'Jute & Mesta', 'Linseed', 'Maize', 'Mesta',
    'Niger seed', 'Nine Oilseeds', 'Onion', 'Other Pulses', 'Potato', 'Ragi',
    'Rapeseed &Mustard', 'Rice', 'Rubber', 'Safflower', 'Sannhamp', 'Sesamum',
    'Small millets', 'Soyabean', 'Sugarcane', 'Sunflower', 'Sweet potato',
    'Tapioca', 'Tea', 'Tobacco', 'Total Fibers', 'Total Foodgrains',
    'Total Fruits & Vegetables', 'Total Non-Food grains', 'Total Oilseeds',
    'Total Pulses', 'Total Spices', 'Turmeric', 'Wheat'
];

// DOM Elements
let predictionForm;
let resultsContainer;
let loadingOverlay;
let cropSelect;

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

function initializeApp() {
    // Get DOM elements
    predictionForm = document.getElementById('predictionForm');
    resultsContainer = document.getElementById('resultsContainer');
    loadingOverlay = document.getElementById('loadingOverlay');
    cropSelect = document.getElementById('crop');
    
    // Populate crop dropdown
    populateCropDropdown();
    
    // Add event listeners
    addEventListeners();
    
    // Initialize smooth scrolling
    initializeSmoothScrolling();
    
    // Initialize file upload
    initializeFileUpload();
    
    console.log('Crop Yield Prediction App initialized successfully');
}

async function populateCropDropdown() {
    // Clear existing options (except the first placeholder)
    cropSelect.innerHTML = '<option value="">Loading crops...</option>';

    try {
        // Try to get crops from API
        const response = await fetch('/api/crops');
        const result = await response.json();

        let crops = AVAILABLE_CROPS; // fallback

        if (response.ok && result.success) {
            crops = result.data;
            console.log(`Loaded ${crops.length} crops from ${result.source}`);
        } else {
            console.log('Using default crop list');
        }

        // Clear and populate dropdown
        cropSelect.innerHTML = '<option value="">Select a crop...</option>';

        crops.forEach(crop => {
            const option = document.createElement('option');
            option.value = crop.trim();
            option.textContent = crop.trim();
            cropSelect.appendChild(option);
        });

        console.log(`Populated ${crops.length} crop options`);

    } catch (error) {
        console.error('Failed to load crops from API:', error);

        // Fallback to default crops
        cropSelect.innerHTML = '<option value="">Select a crop...</option>';

        AVAILABLE_CROPS.forEach(crop => {
            const option = document.createElement('option');
            option.value = crop.trim();
            option.textContent = crop.trim();
            cropSelect.appendChild(option);
        });

        console.log(`Populated ${AVAILABLE_CROPS.length} default crop options`);
    }
}

function addEventListeners() {
    // Form submission
    predictionForm.addEventListener('submit', handlePredictionSubmit);
    
    // Navigation links
    document.querySelectorAll('.nav-link').forEach(link => {
        link.addEventListener('click', handleNavigation);
    });
    
    // Form input validation
    document.querySelectorAll('input[type="number"]').forEach(input => {
        input.addEventListener('input', validateNumericInput);
    });
    
    // CSV file upload
    const csvFileInput = document.getElementById('csvFile');
    if (csvFileInput) {
        csvFileInput.addEventListener('change', handleCSVUpload);
    }
}

function handleNavigation(e) {
    e.preventDefault();
    
    // Remove active class from all nav links
    document.querySelectorAll('.nav-link').forEach(link => {
        link.classList.remove('active');
    });
    
    // Add active class to clicked link
    e.target.classList.add('active');
    
    // Get target section
    const targetId = e.target.getAttribute('href');
    const targetSection = document.querySelector(targetId);
    
    if (targetSection) {
        // Smooth scroll to section
        targetSection.scrollIntoView({
            behavior: 'smooth',
            block: 'start'
        });
    }
}

function initializeSmoothScrolling() {
    // Update active nav link based on scroll position
    window.addEventListener('scroll', () => {
        const sections = document.querySelectorAll('.section');
        const navLinks = document.querySelectorAll('.nav-link');
        
        let currentSection = '';
        
        sections.forEach(section => {
            const sectionTop = section.offsetTop - 100;
            const sectionHeight = section.offsetHeight;
            
            if (window.scrollY >= sectionTop && window.scrollY < sectionTop + sectionHeight) {
                currentSection = section.getAttribute('id');
            }
        });
        
        navLinks.forEach(link => {
            link.classList.remove('active');
            if (link.getAttribute('href') === `#${currentSection}`) {
                link.classList.add('active');
            }
        });
    });
}

function validateNumericInput(e) {
    const input = e.target;
    const value = parseFloat(input.value);
    
    // Remove any existing error styling
    input.classList.remove('error');
    
    // Validate based on input type
    if (input.id === 'year') {
        if (value < 2000 || value > 2030) {
            showInputError(input, 'Year must be between 2000 and 2030');
        }
    } else if (input.id === 'production' || input.id === 'area') {
        if (value < 0) {
            showInputError(input, 'Value must be positive');
        }
    }
}

function showInputError(input, message) {
    input.classList.add('error');
    
    // Remove existing error message
    const existingError = input.parentNode.querySelector('.error-message');
    if (existingError) {
        existingError.remove();
    }
    
    // Add new error message
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-message';
    errorDiv.textContent = message;
    errorDiv.style.color = '#e53e3e';
    errorDiv.style.fontSize = '0.875rem';
    errorDiv.style.marginTop = '0.25rem';
    
    input.parentNode.appendChild(errorDiv);
}

async function handlePredictionSubmit(e) {
    e.preventDefault();
    
    // Get form data
    const formData = new FormData(predictionForm);
    const predictionData = {
        crop: formData.get('crop'),
        year: parseInt(formData.get('year')),
        production: parseFloat(formData.get('production')),
        area: parseFloat(formData.get('area'))
    };
    
    // Validate form data
    if (!validatePredictionData(predictionData)) {
        return;
    }
    
    // Show loading overlay
    showLoading(true);
    
    try {
        // Simulate API call (replace with actual backend call)
        const result = await simulatePrediction(predictionData);
        
        // Display results
        displayPredictionResults(result);
        
        // Show results container with animation
        resultsContainer.classList.add('show');
        
        // Scroll to results
        resultsContainer.scrollIntoView({
            behavior: 'smooth',
            block: 'nearest'
        });
        
    } catch (error) {
        console.error('Prediction failed:', error);
        showErrorMessage('Prediction failed. Please try again.');
    } finally {
        showLoading(false);
    }
}

function validatePredictionData(data) {
    const errors = [];
    
    if (!data.crop) {
        errors.push('Please select a crop type');
    }
    
    if (!data.year || data.year < 2000 || data.year > 2030) {
        errors.push('Please enter a valid year (2000-2030)');
    }
    
    if (!data.production || data.production <= 0) {
        errors.push('Please enter a valid production value');
    }
    
    if (!data.area || data.area <= 0) {
        errors.push('Please enter a valid area value');
    }
    
    if (errors.length > 0) {
        showErrorMessage(errors.join('\n'));
        return false;
    }
    
    return true;
}

// Make actual prediction API call
async function simulatePrediction(data) {
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.details || result.error || 'Prediction failed');
        }

        if (!result.success) {
            throw new Error(result.error || 'Prediction failed');
        }

        return result.data;

    } catch (error) {
        console.error('API call failed:', error);

        // Fallback to simulation if API is not available
        console.log('Falling back to simulation...');
        return await simulatePredictionFallback(data);
    }
}

// Fallback simulation function
async function simulatePredictionFallback(data) {
    // Simulate network delay
    await new Promise(resolve => setTimeout(resolve, 1000));

    // Simple yield calculation for demonstration
    const baseYield = (data.production / data.area) * 10;
    const cropFactor = getCropFactor(data.crop);
    const yearFactor = (data.year - 2000) * 0.1;

    const predictedYield = baseYield * cropFactor + yearFactor + (Math.random() * 10 - 5);
    const confidence = 15; // ±15 units confidence interval

    return {
        input: data,
        prediction: {
            yield: Math.max(0, predictedYield),
            confidence_lower: Math.max(0, predictedYield - confidence),
            confidence_upper: predictedYield + confidence
        },
        metadata: {
            model_type: 'XGBRegressor (Simulated)',
            prediction_timestamp: new Date().toISOString()
        }
    };
}

function getCropFactor(crop) {
    // Simple crop factors for demonstration
    const factors = {
        'Rice': 1.2,
        'Wheat': 1.1,
        'Maize': 1.0,
        'Sugarcane': 0.8,
        'Cotton(lint)': 0.6,
        'Groundnut': 1.3,
        'Soyabean': 1.1
    };
    
    return factors[crop] || 1.0;
}

function displayPredictionResults(result) {
    // Update main result
    const predictedYield = document.getElementById('predictedYield');
    predictedYield.textContent = result.prediction.yield.toFixed(2);
    
    // Update confidence interval
    updateConfidenceInterval(result.prediction);
    
    // Update metadata
    updatePredictionMetadata(result.metadata);
    
    // Add animation effect
    animateResultValue(predictedYield, result.prediction.yield);
}

function updateConfidenceInterval(prediction) {
    const lowerBound = document.getElementById('lowerBound');
    const upperBound = document.getElementById('upperBound');
    const intervalRange = document.getElementById('intervalRange');
    const intervalMarker = document.getElementById('intervalMarker');
    
    lowerBound.textContent = prediction.confidence_lower.toFixed(2);
    upperBound.textContent = prediction.confidence_upper.toFixed(2);
    
    // Calculate interval visualization
    const range = prediction.confidence_upper - prediction.confidence_lower;
    const markerPosition = ((prediction.yield - prediction.confidence_lower) / range) * 100;
    
    intervalRange.style.width = '100%';
    intervalMarker.style.left = `${markerPosition}%`;
}

function updatePredictionMetadata(metadata) {
    const modelType = document.getElementById('modelType');
    const predictionTime = document.getElementById('predictionTime');
    
    modelType.textContent = metadata.model_type;
    predictionTime.textContent = new Date(metadata.prediction_timestamp).toLocaleString();
}

function animateResultValue(element, finalValue) {
    const duration = 1000; // 1 second
    const steps = 60;
    const increment = finalValue / steps;
    let currentValue = 0;
    let step = 0;
    
    const animation = setInterval(() => {
        currentValue += increment;
        element.textContent = currentValue.toFixed(2);
        
        step++;
        if (step >= steps) {
            clearInterval(animation);
            element.textContent = finalValue.toFixed(2);
        }
    }, duration / steps);
}

function showLoading(show) {
    if (show) {
        loadingOverlay.style.display = 'flex';
        document.getElementById('predictBtn').disabled = true;
    } else {
        loadingOverlay.style.display = 'none';
        document.getElementById('predictBtn').disabled = false;
    }
}

function showErrorMessage(message) {
    // Create error notification
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-notification';
    errorDiv.innerHTML = `
        <div class="error-content">
            <i class="fas fa-exclamation-triangle"></i>
            <span>${message}</span>
            <button onclick="this.parentElement.parentElement.remove()">×</button>
        </div>
    `;
    
    // Add styles
    errorDiv.style.cssText = `
        position: fixed;
        top: 100px;
        right: 20px;
        background: #fed7d7;
        color: #c53030;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #e53e3e;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        z-index: 1000;
        max-width: 400px;
        animation: slideIn 0.3s ease;
    `;
    
    document.body.appendChild(errorDiv);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        if (errorDiv.parentNode) {
            errorDiv.remove();
        }
    }, 5000);
}

// File Upload Functionality
function initializeFileUpload() {
    const fileUploadArea = document.getElementById('fileUploadArea');
    const csvFileInput = document.getElementById('csvFile');

    if (!fileUploadArea || !csvFileInput) return;

    // Drag and drop events
    fileUploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        fileUploadArea.style.borderColor = '#667eea';
        fileUploadArea.style.background = 'rgba(102, 126, 234, 0.1)';
    });

    fileUploadArea.addEventListener('dragleave', (e) => {
        e.preventDefault();
        fileUploadArea.style.borderColor = '#cbd5e0';
        fileUploadArea.style.background = 'transparent';
    });

    fileUploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        fileUploadArea.style.borderColor = '#cbd5e0';
        fileUploadArea.style.background = 'transparent';

        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleCSVFile(files[0]);
        }
    });

    fileUploadArea.addEventListener('click', () => {
        csvFileInput.click();
    });
}

function handleCSVUpload(e) {
    const file = e.target.files[0];
    if (file) {
        handleCSVFile(file);
    }
}

function handleCSVFile(file) {
    if (!file.name.toLowerCase().endsWith('.csv')) {
        showErrorMessage('Please select a CSV file');
        return;
    }

    const reader = new FileReader();
    reader.onload = function(e) {
        try {
            const csvData = parseCSV(e.target.result);
            processBatchPrediction(csvData);
        } catch (error) {
            console.error('CSV parsing error:', error);
            showErrorMessage('Error parsing CSV file. Please check the format.');
        }
    };

    reader.readAsText(file);
}

function parseCSV(csvText) {
    const lines = csvText.trim().split('\n');
    const headers = lines[0].split(',').map(h => h.trim());

    // Validate headers
    const requiredHeaders = ['Crop', 'Year', 'Production', 'Area'];
    const missingHeaders = requiredHeaders.filter(h => !headers.includes(h));

    if (missingHeaders.length > 0) {
        throw new Error(`Missing required columns: ${missingHeaders.join(', ')}`);
    }

    const data = [];
    for (let i = 1; i < lines.length; i++) {
        const values = lines[i].split(',').map(v => v.trim());
        const row = {};

        headers.forEach((header, index) => {
            row[header] = values[index];
        });

        data.push(row);
    }

    return data;
}

async function processBatchPrediction(csvData) {
    showLoading(true);

    try {
        const results = [];

        // Process each row
        for (const row of csvData) {
            const predictionData = {
                crop: row.Crop,
                year: parseInt(row.Year),
                production: parseFloat(row.Production),
                area: parseFloat(row.Area)
            };

            if (validatePredictionData(predictionData)) {
                const result = await simulatePrediction(predictionData);
                results.push(result);
            }
        }

        // Display batch results
        displayBatchResults(results);

    } catch (error) {
        console.error('Batch prediction failed:', error);
        showErrorMessage('Batch prediction failed. Please check your data.');
    } finally {
        showLoading(false);
    }
}

function displayBatchResults(results) {
    // Create results table
    const tableHTML = `
        <div class="batch-results">
            <h4>Batch Prediction Results</h4>
            <div class="results-table-container">
                <table class="results-table">
                    <thead>
                        <tr>
                            <th>Crop</th>
                            <th>Year</th>
                            <th>Production</th>
                            <th>Area</th>
                            <th>Predicted Yield</th>
                            <th>Confidence Range</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${results.map(result => `
                            <tr>
                                <td>${result.input.crop}</td>
                                <td>${result.input.year}</td>
                                <td>${result.input.production}</td>
                                <td>${result.input.area}</td>
                                <td><strong>${result.prediction.yield.toFixed(2)}</strong></td>
                                <td>${result.prediction.confidence_lower.toFixed(2)} - ${result.prediction.confidence_upper.toFixed(2)}</td>
                            </tr>
                        `).join('')}
                    </tbody>
                </table>
            </div>
            <button class="btn-secondary" onclick="downloadResults(${JSON.stringify(results).replace(/"/g, '&quot;')})">
                <i class="fas fa-download"></i> Download Results
            </button>
        </div>
    `;

    // Find batch prediction section and add results
    const batchSection = document.querySelector('.batch-prediction');
    const existingResults = batchSection.querySelector('.batch-results');
    if (existingResults) {
        existingResults.remove();
    }

    batchSection.insertAdjacentHTML('beforeend', tableHTML);

    // Scroll to results
    batchSection.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest'
    });
}

function downloadResults(results) {
    // Convert results to CSV
    const csvContent = [
        'Crop,Year,Production,Area,Predicted_Yield,Confidence_Lower,Confidence_Upper',
        ...results.map(result =>
            `${result.input.crop},${result.input.year},${result.input.production},${result.input.area},${result.prediction.yield.toFixed(2)},${result.prediction.confidence_lower.toFixed(2)},${result.prediction.confidence_upper.toFixed(2)}`
        )
    ].join('\n');

    // Create download link
    const blob = new Blob([csvContent], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `crop_yield_predictions_${new Date().toISOString().split('T')[0]}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
}

// Modal functionality for image viewing
function openModal(imageSrc) {
    const modal = document.getElementById('imageModal');
    const modalImage = document.getElementById('modalImage');

    modalImage.src = imageSrc;
    modal.style.display = 'block';

    // Close modal when clicking outside the image
    modal.addEventListener('click', function(e) {
        if (e.target === modal) {
            closeModal();
        }
    });
}

function closeModal() {
    const modal = document.getElementById('imageModal');
    modal.style.display = 'none';
}

// Add CSS for error styling and animations
const additionalStyles = `
    <style>
        .error {
            border-color: #e53e3e !important;
            box-shadow: 0 0 0 3px rgba(229, 62, 62, 0.1) !important;
        }

        @keyframes slideIn {
            from {
                transform: translateX(100%);
                opacity: 0;
            }
            to {
                transform: translateX(0);
                opacity: 1;
            }
        }

        .results-table-container {
            overflow-x: auto;
            margin: 1rem 0;
        }

        .results-table {
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }

        .results-table th,
        .results-table td {
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid #e2e8f0;
        }

        .results-table th {
            background: #f7fafc;
            font-weight: 600;
            color: #2d3748;
        }

        .results-table tr:hover {
            background: #f7fafc;
        }

        .batch-results {
            margin-top: 2rem;
            padding: 2rem;
            background: white;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        }

        .batch-results h4 {
            margin-bottom: 1rem;
            color: #2d3748;
        }
    </style>
`;

// Add the additional styles to the document
document.head.insertAdjacentHTML('beforeend', additionalStyles);

console.log('Crop Yield Prediction Frontend loaded successfully');
