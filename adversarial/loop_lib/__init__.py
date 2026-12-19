# loop_lib — Generator↔Detector adversarial alignment 구현

# stdout/stderr 를 UTF-8 로 고정한다. POSIX 로케일 컨테이너(LANG 비어 있음)나
# cp949 콘솔에서는 기본 인코딩으로 한글·유니코드를 출력할 때 오류가 난다.
# 모든 스크립트가 이 패키지를 import 하므로 여기 한 곳에서 처리한다.
import sys as _sys

for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
