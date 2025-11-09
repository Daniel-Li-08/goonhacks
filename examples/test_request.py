import requests
import sys

SERVER = 'http://127.0.0.1:1909'

def upload_image(path):
    with open(path, 'rb') as f:
        files = {'image': f}
        r = requests.post(f"{SERVER}/upload", files=files)
        print('Status:', r.status_code)
        print('Body:', r.text)

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python examples/test_request.py /path/to/image.jpg')
        sys.exit(1)
    upload_image(sys.argv[1])
