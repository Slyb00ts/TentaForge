// =============================================================================
// File: error.rs
// Description: The typed refusals of the audio front end, one variant per reason a client can be told.
// Example: AudioError::TooLong.reason()
// =============================================================================

/// **Why an upload was refused**, typed so the serving route can name it (`audio_unreadable`,
/// `audio_too_long`, ...) without parsing a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioError {
    /// The bytes are not a WAV file this reader understands; the reason names the first check that failed.
    Unreadable(&'static str),
    /// A WAV encoding that is well formed but not read here (a compressed format tag, a bit depth).
    Unsupported(&'static str),
    /// More bytes than the limit allows.
    TooLarge,
    /// A decoded duration over the limit.
    TooLong,
    /// More channels than the limit allows.
    TooManyChannels(u16),
    /// A sample rate outside the limit, or one the resampler does not serve.
    SampleRate(u32),
}

impl AudioError {
    /// The short typed name the HTTP answer carries.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Unreadable(_) | Self::Unsupported(_) | Self::SampleRate(_) => "audio_unreadable",
            Self::TooLarge => "audio_too_large",
            Self::TooLong => "audio_too_long",
            Self::TooManyChannels(_) => "audio_unreadable",
        }
    }
}

impl core::fmt::Display for AudioError {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unreadable(why) => write!(out, "the audio is not a readable WAV file: {why}"),
            Self::Unsupported(what) => write!(out, "the WAV encoding is not supported: {what}"),
            Self::TooLarge => write!(out, "the audio file is larger than the limit"),
            Self::TooLong => write!(out, "the audio is longer than the limit"),
            Self::TooManyChannels(count) => write!(out, "{count} channels is more than the limit"),
            Self::SampleRate(rate) => write!(out, "a sample rate of {rate} Hz is not served"),
        }
    }
}

impl std::error::Error for AudioError {}
