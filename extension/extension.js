const vscode = require('vscode');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

let pythonProcess = null;
let requestCounter = 0;
const activeRequests = new Map();
let outputChannel = null;

function log(message) {
    if (outputChannel) {
        outputChannel.appendLine(`[${new Date().toLocaleTimeString()}] ${message}`);
    }
}

function startDaemon() {
    if (pythonProcess) {
        log('Daemon already running. Stopping it first...');
        stopDaemon();
    }

    const config = vscode.workspace.getConfiguration('sql-slm');
    const pythonPath = config.get('pythonPath') || 'python';
    const modelPath = config.get('modelPath') || 'checkpoints/SQL-v2.0/sql_slm_best.pt';
    const dbPath = config.get('dbPath') || '';
    const serverScript = path.join(__dirname, '..', 'src', 'autocomplete_server.py');

    let resolvedModelPath = modelPath;
    if (!path.isAbsolute(modelPath)) {
        const workspaceFolders = vscode.workspace.workspaceFolders;
        const workspaceRoot = (workspaceFolders && workspaceFolders.length > 0) ? workspaceFolders[0].uri.fsPath : null;

        const candidates = [];
        if (workspaceRoot) {
            candidates.push(path.resolve(workspaceRoot, modelPath));
            candidates.push(path.resolve(workspaceRoot, 'sql-llm', modelPath));
        }
        candidates.push(path.resolve(__dirname, '..', modelPath));

        const found = candidates.find(c => fs.existsSync(c));
        if (found) {
            resolvedModelPath = found;
        } else if (workspaceRoot) {
            resolvedModelPath = path.resolve(workspaceRoot, modelPath);
        } else {
            resolvedModelPath = path.resolve(__dirname, '..', modelPath);
        }
    }

    log(`Spawning SQL daemon: "${pythonPath}" "${serverScript}"`);

    try {
        pythonProcess = spawn(pythonPath, [serverScript], {
            cwd: path.join(__dirname, '..'),
            stdio: ['pipe', 'pipe', 'pipe']
        });

        pythonProcess.stdout.on('data', (data) => {
            const lines = data.toString().split('\n');
            for (const line of lines) {
                if (!line.trim()) continue;
                try {
                    const res = JSON.parse(line.trim());
                    if (res.id !== undefined && activeRequests.has(res.id)) {
                        const { resolve } = activeRequests.get(res.id);
                        activeRequests.delete(res.id);
                        resolve(res.completion || '');
                    }
                } catch (err) {
                    log(`[STDOUT (raw)] ${line}`);
                }
            }
        });

        pythonProcess.stderr.on('data', (data) => {
            log(`[STDERR] ${data.toString().trim()}`);
        });

        pythonProcess.on('close', (code) => {
            log(`Daemon exited with code ${code}`);
            pythonProcess = null;
        });

        if (resolvedModelPath && fs.existsSync(resolvedModelPath)) {
            pythonProcess.stdin.write(JSON.stringify({ action: 'load_checkpoint', checkpoint: resolvedModelPath }) + '\n');
        }
        if (dbPath && fs.existsSync(dbPath)) {
            pythonProcess.stdin.write(JSON.stringify({ action: 'set_db', db: dbPath }) + '\n');
        }

    } catch (err) {
        log(`Failed to spawn Python process: ${err.message}`);
        vscode.window.showErrorMessage(`Failed to start SQL SLM: ${err.message}`);
    }
}

function stopDaemon() {
    if (pythonProcess) {
        pythonProcess.kill();
        pythonProcess = null;
    }
}

function activate(context) {
    outputChannel = vscode.window.createOutputChannel('SQL IntelliSense SLM');
    context.subscriptions.push(outputChannel);
    log('SQL IntelliSense SLM extension activated.');

    startDaemon();

    const provider = {
        provideInlineCompletionItems(document, position, token) {
            if (!pythonProcess) {
                return [];
            }

            const linePrefix = document.getText(new vscode.Range(new vscode.Position(0, 0), position));
            if (!linePrefix.trim()) {
                return [];
            }

            const requestId = ++requestCounter;
            return new Promise((resolve) => {
                const timer = setTimeout(() => {
                    if (activeRequests.has(requestId)) {
                        activeRequests.delete(requestId);
                        resolve([]);
                    }
                }, 800);

                activeRequests.set(requestId, {
                    resolve: (completionText) => {
                        clearTimeout(timer);
                        if (!completionText || token.isCancellationRequested) {
                            resolve([]);
                            return;
                        }
                        const item = new vscode.InlineCompletionItem(completionText, new vscode.Range(position, position));
                        resolve([item]);
                    }
                });

                const payload = JSON.stringify({
                    id: requestId,
                    action: 'complete',
                    prompt: linePrefix,
                    max_tokens: 30,
                    temperature: 0.5,
                    top_k: 5
                }) + '\n';

                try {
                    pythonProcess.stdin.write(payload);
                } catch (e) {
                    activeRequests.delete(requestId);
                    resolve([]);
                }
            });
        }
    };

    const selector = { scheme: 'file', language: 'sql' };
    const registration = vscode.languages.registerInlineCompletionItemProvider(selector, provider);
    context.subscriptions.push(registration);

    const restartCmd = vscode.commands.registerCommand('sql-slm.restartDaemon', () => {
        log('Restarting daemon per user command...');
        startDaemon();
        vscode.window.showInformationMessage('SQL IntelliSense SLM daemon restarted.');
    });
    context.subscriptions.push(restartCmd);
}

function deactivate() {
    stopDaemon();
}

module.exports = {
    activate,
    deactivate
};

