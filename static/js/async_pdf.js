function generatePDFAsync(siteName) {
    const btn = document.getElementById(`btn-${siteName.replace(/\s+/g, '_')}`);
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Processing...';
    btn.disabled = true;

    fetch(`/request_pdf/${encodeURIComponent(siteName)}`)
        .then(response => response.json())
        .then(data => {
            checkTaskStatus(data.task_id, btn);
        });
}

function checkTaskStatus(taskId, btn) {
    fetch(`/task_status/${taskId}`)
        .then(response => response.json())
        .then(data => {
            if (data.state === 'SUCCESS') {
                btn.innerHTML = '<i class="fas fa-download"></i> Download Ready';
                btn.classList.replace('btn-outline-secondary', 'btn-success');
                btn.onclick = () => window.location.href = data.result.file_url;
                btn.disabled = false;
            } else if (data.state === 'PENDING' || data.state === 'PROCESSING') {
                setTimeout(() => checkTaskStatus(taskId, btn), 2000);
            }
        });
}