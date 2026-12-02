# Isolated MoviePy 1.x CPU environment

The A100 training environment has no MoviePy/ImageIO and uses NumPy2.2.6.
This installer creates a separate CPU venv under `/data/yyy`; it neither
installs into the model venv nor imports/executes a model. Source is authored
only until an A100 execution receipt says otherwise.

The initial A100 attempt found that the system Python lacks `ensurepip`.
The revised installer uses the already installed `uv` to create and bootstrap
the separate venv, without changing system packages. The failed `001` output
is retained; the revised environment uses a fresh `002` directory.

MoviePy1.0.3's setup imports `setuptools.command.test`; setuptools70.3 retains
that command and includes its wheel builder. The pinned runtime is proposed
compatibility configuration, not a passed clock admission. Save the resolved
freeze and install report. Both FFmpeg environment variables select the system
binary, avoiding a separate downloaded decoder during admission/production.

Primary sources: [MoviePy setup](https://raw.githubusercontent.com/Zulko/moviepy/v1.0.3/setup.py),
[MoviePy configuration](https://raw.githubusercontent.com/Zulko/moviepy/v1.0.3/moviepy/config_defaults.py),
[ImageIO FFmpeg selection](https://raw.githubusercontent.com/imageio/imageio-ffmpeg/v0.6.0/imageio_ffmpeg/_utils.py),
[setuptools wheel builder](https://raw.githubusercontent.com/pypa/setuptools/v70.3.0/setuptools/command/bdist_wheel.py).

After installation, run the six synthetic clock cases from
`official_ovo_next_20261202`, then measure eight real clips before deciding the
full production schedule. Environment readiness supplies no media qualification
or official benchmark result. Installation logs/reports remain A100-private.
