# Sürüm yayınlama

Yayın `.github/workflows/publish.yml` ile yapılır ve trusted publishing kullanır: PyPI'a token veya parola girilmez, GitHub Actions kimliğini kendisi doğrular.

## Bir kerelik kurulum

1. **TestPyPI'da pending publisher:** https://test.pypi.org/manage/account/publishing/ adresinde "Add a new pending publisher" ile:
   - PyPI Project Name: `tunelint`
   - Owner: `beyzanurulu`
   - Repository name: `tunelint`
   - Workflow name: `publish.yml`
   - Environment name: `testpypi`
2. **PyPI'da pending publisher:** https://pypi.org/manage/account/publishing/ adresinde aynı bilgilerle, yalnızca environment adı `pypi` olacak.
3. **GitHub environment'ları:** repo > Settings > Environments altında `testpypi` ve `pypi` adlı iki environment oluştur. İstersen `pypi` için "Required reviewers" ile her yayında onay iste.

## 1. Önce TestPyPI

1. Yerelde paketin derlendiğini kontrol et:
   ```bash
   pip install build twine
   python -m build
   twine check dist/*
   ```
2. Değişiklikleri `main`'e gönder, CI'ın yeşil olduğunu gör.
3. GitHub > Actions > **Publish** > **Run workflow** (`main` dalı). Bu çalışma yalnızca TestPyPI'a yükler.
4. Temiz bir ortamda TestPyPI'dan kur ve dene. Bağımlılıklar TestPyPI'da olmadığı için gerçek PyPI'dan gelmeli:
   ```bash
   python -m venv /tmp/tl && . /tmp/tl/bin/activate
   pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ tunelint
   tunelint --help
   ```

TestPyPI aynı sürüm numarasının ikinci kez yüklenmesine izin vermez. Tekrar denemen gerekirse `pyproject.toml`'da sürümü artır (örneğin `0.1.1.dev1`).

## 2. PyPI

1. `pyproject.toml`'daki `version` istediğin sürüm mü kontrol et (örneğin `0.1.0`).
2. Aynı sürümle etiketle ve gönder:
   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```
3. Publish iş akışı etiketin pyproject sürümüyle aynı olduğunu kontrol eder, paketi derler ve PyPI'a yükler.
4. https://pypi.org/project/tunelint/ sayfasını ve `pip install tunelint` komutunu kontrol et.
