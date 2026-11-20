"""REST API загрузки и анализа числовых TXT/CSV файлов."""
import io
from pathlib import Path
import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import uvicorn
import config as cfg
from signal_processor import process_biosignal

app = FastAPI(title='ECG Processor — вариант 8', version='1.0.0',
              description='Удаление тренда, ФНЧ 35 Гц, локализация Q и S, параметры QRS.')

@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(status_code=422, content={'status': 'error', 'message': 'Некорректные параметры запроса'})


def parse_signal(contents: bytes, column: int) -> list:
    text = contents.decode('utf-8-sig').strip()
    if not text:
        raise ValueError('Пустой файл')
    first = next((line for line in text.splitlines() if line.strip() and not line.lstrip().startswith('#')), '')
    delimiter = ',' if ',' in first else (';' if ';' in first else None)
    matrix = np.loadtxt(io.StringIO(text), delimiter=delimiter, ndmin=2)
    if column >= matrix.shape[1]:
        raise ValueError('Выбранный столбец отсутствует в файле')
    return matrix[:, column].tolist()

@app.get('/health')
async def health():
    return {'status': 'success', 'variant': 8}

@app.post('/analyze', summary='Загрузить ЭКГ и рассчитать параметры QRS')
async def analyze_signal(file: UploadFile = File(...),
                         fs: float = Query(cfg.DEFAULT_FS, gt=70),
                         column: int = Query(0, ge=0)):
    try:
        if Path(file.filename or '').suffix.lower() not in ('.txt', '.csv'):
            raise ValueError('Разрешены только .txt и .csv')
        contents = await file.read(cfg.MAX_FILE_BYTES + 1)
        if len(contents) > cfg.MAX_FILE_BYTES:
            return JSONResponse(status_code=413, content={'status': 'error', 'message': 'Файл превышает 20 МБ'})
        raw = parse_signal(contents, column)
        result = process_biosignal(raw, fs)
        return {'status': 'success', 'fs': fs, 'column': column, **result}
    except (ValueError, UnicodeError) as exc:
        return JSONResponse(status_code=400, content={'status': 'error', 'message': str(exc)})
    finally:
        await file.close()

if __name__ == '__main__':
    uvicorn.run('app:app', host='127.0.0.1', port=8000, reload=True)
