"""REST API загрузки и анализа числовых TXT/CSV файлов."""
import io
from pathlib import Path
from typing import Literal, Optional
import numpy as np
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html
import uvicorn
import config as cfg
from signal_processor import process_biosignal

BASE_DIR = Path(__file__).resolve().parent


class ErrorResponse(BaseModel):
    status: Literal['error'] = 'error'
    message: str = Field(description='Причина ошибки на русском языке')


class QRSComplex(BaseModel):
    q_index: int = Field(description='Индекс минимума Q, с нуля')
    r_index: int = Field(description='Индекс максимума R, с нуля')
    s_index: int = Field(description='Индекс минимума S, с нуля')


class CalculatedFeatures(BaseModel):
    complex_count: int
    mean_qrs_amplitude: Optional[float] = Field(description='Среднее R − (Q + S)/2, в единицах входа; null при отсутствии QRS')
    mean_qrs_asymmetry_index: Optional[float] = Field(description='Средняя временная асимметрия ((R−Q)−(S−R))/(S−Q); null при отсутствии QRS')
    qrs_amplitudes: list[float]
    qrs_asymmetry_indices: list[float]


class AnalysisResult(BaseModel):
    status: Literal['success'] = 'success'
    fs: float = Field(description='Частота дискретизации, Гц')
    column: int = Field(description='Индекс выбранного столбца, с нуля')
    raw_signal: list[float]
    filtered_signal: list[float]
    detected_events: list[int] = Field(description='Отсортированные индексы Q и S без повторений')
    qrs_complexes: list[QRSComplex]
    calculated_features: CalculatedFeatures


app = FastAPI(title='Анализ ЭКГ — вариант 8', version='1.2.0',
              docs_url=None, redoc_url=None,
              description='Удаление тренда, ФНЧ 35 Гц, локализация Q и S, параметры QRS.')

app.mount('/static', StaticFiles(directory=BASE_DIR / 'static'), name='static')

@app.get('/', include_in_schema=False)
@app.get('/interface', include_in_schema=False)
async def interface():
    return FileResponse(BASE_DIR / 'interface.html', media_type='text/html')


@app.get('/docs', include_in_schema=False)
async def swagger_docs():
    """Интерактивная документация с локальными ресурсами, без CDN."""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title='API анализа ЭКГ — Swagger UI',
        swagger_js_url='/static/swagger-ui-bundle.js',
        swagger_css_url='/static/swagger-ui.css',
        swagger_favicon_url='data:,',
        swagger_ui_parameters={'tryItOutEnabled': True},
    )


@app.get('/swagger', include_in_schema=False)
@app.get('/redoc', include_in_schema=False)
async def docs_alias():
    return RedirectResponse('/docs')


@app.get('/example', include_in_schema=False)
async def example_signal():
    return FileResponse(BASE_DIR / 'test_data' / 'raw_signal.txt',
                        media_type='text/plain', filename='Тестовый сигнал ЭКГ.txt')


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(status_code=422, content={'status': 'error', 'message': 'Некорректные параметры запроса'})


def parse_signal(contents: bytes, column: int) -> list:
    try:
        text = contents.decode('utf-8-sig').strip()
    except UnicodeError:
        raise ValueError('Не удалось прочитать файл. Сохраните его в кодировке UTF-8.') from None
    if not text:
        raise ValueError('Пустой файл')
    first = next((line for line in text.splitlines() if line.strip() and not line.lstrip().startswith('#')), '')
    delimiter = ',' if ',' in first else (';' if ';' in first else None)
    try:
        matrix = np.loadtxt(io.StringIO(text), delimiter=delimiter, ndmin=2)
    except ValueError:
        raise ValueError('Файл должен содержать числовые столбцы без заголовков и с одинаковым числом значений в строках. Десятичный разделитель — точка.') from None
    if column >= matrix.shape[1]:
        raise ValueError('Выбранный столбец отсутствует в файле')
    return matrix[:, column].tolist()

@app.get('/health', summary='Проверить состояние сервера')
async def health():
    return {'status': 'success', 'variant': 8}

@app.post('/analyze', summary='Загрузить ЭКГ и рассчитать параметры QRS',
          response_model=AnalysisResult,
          responses={400: {'model': ErrorResponse, 'description': 'Ошибка файла или данных'},
                     413: {'model': ErrorResponse, 'description': 'Превышен размер файла'},
                     422: {'model': ErrorResponse, 'description': 'Ошибка параметров или отсутствует файл'}})
async def analyze_signal(file: UploadFile = File(..., description='Числовой TXT/CSV в UTF-8 без заголовков'),
                         fs: float = Query(cfg.DEFAULT_FS, gt=2 * cfg.CUTOFF_HZ, description='Частота записи в Гц, строго больше 70'),
                         column: int = Query(0, ge=0, description='Номер столбца: 0 — первый, 1 — второй')):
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
