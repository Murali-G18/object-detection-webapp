document.addEventListener('DOMContentLoaded', function() {
    const startBtn = document.getElementById('start-btn');
    const stopBtn = document.getElementById('stop-btn');
    const videoFeed = document.querySelector('.detection-area img');
    const objectCounts = document.getElementById('object-counts');
    
    // WebSocket for real-time updates
    const socket = new WebSocket(`ws://${window.location.hostname}:5000`);
    
    socket.onmessage = function(event) {
        const data = JSON.parse(event.data);
        if (data.type === 'counts') {
            objectCounts.textContent = Object.entries(data.counts)
                .map(([key, value]) => `${key}: ${value}`)
                .join('\n');
        }
    };
    
    startBtn.addEventListener('click', function() {
        fetch('/start_detection')
            .then(response => response.json())
            .then(data => console.log(data));
    });
    
    stopBtn.addEventListener('click', function() {
        fetch('/stop_detection')
            .then(response => response.json())
            .then(data => console.log(data));
    });
    
    // Periodically update counts (fallback if WebSocket fails)
    setInterval(() => {
        fetch('/get_counts')
            .then(response => response.json())
            .then(data => {
                objectCounts.textContent = Object.entries(data)
                    .map(([key, value]) => `${key}: ${value}`)
                    .join('\n');
            });
    }, 1000);
});