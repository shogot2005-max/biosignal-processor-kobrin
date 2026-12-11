import sys
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app
from signal_processor import filter_signal, process_biosignal
from test_data.generate_signal import generate

client = TestClient(app)


def upload(content, name='signal.txt', **params):
    return client.post('/analyze', files={'file': (name, content)}, params=params)


def test_model_landmarks():
    result = process_biosignal(generate())
    assert result['calculated_features']['complex_count'] == 12
    for c, expected in zip(result['qrs_complexes'], np.arange(.6, 12, 1)*250):
        assert c['q_index'] < c['r_index'] < c['s_index']
        assert abs(c['r_index']-expected) <= 2
        assert abs(c['q_index']-(expected-11)) <= 3
        assert abs(c['s_index']-(expected+13)) <= 3
    y = result['filtered_signal']
    amplitudes = [y[c['r_index']]-(y[c['q_index']]+y[c['s_index']])/2 for c in result['qrs_complexes']]
    assert result['calculated_features']['mean_qrs_amplitude'] == pytest.approx(np.mean(amplitudes))


def test_filter_suppresses_noise_and_polynomial():
    fs = 250
    t = np.arange(2500)/fs
    x = 0.2*t*t + t + np.sin(2*np.pi*50*t)
    y = filter_signal(x, fs)
    assert np.std(y[250:-250]) < .05


def test_constant_no_events():
    r = process_biosignal([0.0]*500)
    assert r['detected_events'] == []
    assert r['calculated_features']['mean_qrs_amplitude'] is None


def test_api_success_and_columns():
    x = generate()
    body = '\n'.join(f'{i},{v}' for i, v in enumerate(x))
    response = upload(body, 'two.csv', column=1)
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'success'
    assert data['calculated_features']['complex_count'] == 12
    assert data['raw_signal'] == x.tolist()
    assert len(data['filtered_signal']) == len(x)


@pytest.mark.parametrize('body,name,params', [('', 'a.txt', {}), ('NaN\n'*100, 'a.txt', {}),
    ('1\n'*100, 'a.exe', {}), ('abc', 'a.txt', {}), ('1\n'*100, 'a.txt', {'column': 1}),
    ('1\n'*10, 'a.txt', {}), (b'\xff', 'a.txt', {})])
def test_bad_files(body, name, params):
    response = upload(body, name, **params)
    assert response.status_code == 400
    assert response.json()['status'] == 'error'


@pytest.mark.parametrize('fs', [0, 70, 'nan', 'inf', 'bad'])
def test_bad_fs(fs):
    response = upload('1\n'*100, fs=fs)
    assert response.status_code in (400, 422)
    assert response.json()['status'] == 'error'


def test_asymmetry_formula():
    result = process_biosignal(generate())
    expected = [((c['r_index']-c['q_index'])-(c['s_index']-c['r_index'])) /
                (c['s_index']-c['q_index']) for c in result['qrs_complexes']]
    assert result['calculated_features']['qrs_asymmetry_indices'] == pytest.approx(expected)
    assert result['calculated_features']['mean_qrs_asymmetry_index'] == pytest.approx(np.mean(expected))


def test_russian_interface_and_example():
    page = client.get('/docs')
    assert page.status_code == 200
    assert 'lang="ru"' in page.text
    example = client.get('/example')
    assert example.status_code == 200
    response = upload(example.content)
    assert response.status_code == 200
    assert response.json()['calculated_features']['complex_count'] == 12


@pytest.mark.parametrize('content', ['текст вместо чисел'.encode('utf-8'), b'\xff'])
def test_file_errors_are_in_russian(content):
    response = upload(content)
    assert response.status_code == 400
    message = response.json()['message']
    assert any('А' <= char <= 'я' for char in message)
    assert 'could not convert' not in message
    assert 'codec' not in message
